import math
import os

import torch
import torch.nn.functional as F
from einops import rearrange
from timm.loss import LabelSmoothingCrossEntropy
from timm.models.layers import DropPath
from torch import nn
from utils.eval import count_parameters

from models.backbone.Swin_Transformer import swin_backbone, PatchMerging, Mlp,swin_backbone_tiny
from models.backbone.Vision_Transformer import vit_backbone

class HighFrequencyDetailComplement(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.freq_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, N, C = x.shape
        H = W = int(math.sqrt(N))

        x_2d = x.reshape(B, H, W, C).permute(0, 3, 1, 2)  # [B, C, H, W]

        # FFT 
        x_fft = torch.fft.rfft2(x_2d, norm='ortho')  # [B, C, H, W//2+1]

        freq_h = torch.fft.fftfreq(H, device=x.device).abs()
        freq_w = torch.fft.rfftfreq(W, device=x.device).abs()
        freq_grid = (freq_h.unsqueeze(1) + freq_w.unsqueeze(0))  # [H, W//2+1]
        freq_grid = freq_grid / (freq_grid.max() + 1e-8)  # [0,1]
        high_freq_mask = 1.0 + freq_grid.unsqueeze(0).unsqueeze(0)  # [1,1,H,W//2+1]

        x_fft = x_fft * high_freq_mask

        # IFFT
        x_enhanced = torch.fft.irfft2(x_fft, s=(H, W), norm='ortho')  # [B, C, H, W]
        x_enhanced = x_enhanced.permute(0, 2, 3, 1).reshape(B, N, C)  # [B, N, C]
        x_enhanced = self.freq_proj(self.norm(x_enhanced))
        out = x + torch.clamp(self.gate, 0, 1) * x_enhanced
        #torch.save(out.detach(), 'visualize3/fhc_out.pt')
        return out

class VeinResponseExtractor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 将token特征投影为单通道叶脉响应
        self.vein_conv1 = nn.Linear(dim, dim // 4)
        self.vein_conv2 = nn.Linear(dim // 4, 1)
        self.norm = nn.LayerNorm(dim // 4)
        self.activation = nn.GELU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 两层MLP提取叶脉响应
        v = self.vein_conv1(x)        # [B, N, C//4]
        v = self.norm(v)
        v = self.activation(v)
        v = self.vein_conv2(v)        # [B, N, 1]
        vein_map = self.sigmoid(v).squeeze(-1)  # [B, N]
        return vein_map
    
class DiscriminativeRegionNet(nn.Module):
    def __init__(self, dim, input_size, backbone=None, parts_ratio=2, num_heads=16,
             feature_weights_pooling=True, att_drop=0.2, head_drop=0.5,
             parts_drop=0.2, num_classes=200, pos=True, parts_base=0., cross_layer=False,
             label_smooth=0.0, mixup=0., backbone_type='hier',
             use_wss=False, wss_select_ratio=0.5, loss_sel_weight=0.1, loss_flat_weight=0.1, use_csa=True,use_crf=None, use_cam=True):
        super(DiscriminativeRegionNet, self).__init__()
        self.num_heads = num_heads
        self.parts_ratio = parts_ratio
        self.input_size = (input_size // 32, input_size // 32) if backbone_type == 'hier' else (
            input_size // 16, input_size // 16)
        self.dim = dim
        self.num_classes = num_classes
        self.fwp = feature_weights_pooling
        self.mixup = mixup
        self.ce = LabelSmoothingCrossEntropy(smoothing=label_smooth)
        self.ls = nn.LogSoftmax(dim=-1)
        self.activation = nn.GELU()
        self.dis = nn.PairwiseDistance(2, 1e-8)
        self.block = CrossScaleAggregator(self.dim, self.input_size, parts_ratio, self.num_heads,
                                        att_drop, parts_drop, pos, parts_base, cross_layer, backbone_type)
        self.backbone_type = backbone_type
        if self.fwp:
            self.pooling = self.feature_weights_pooling
            stage_weights = 4 if cross_layer else 1
            if cross_layer and use_csa: 
                self.stage_mix = nn.Parameter(torch.eye(4))
            else:
                self.pooling_weights = nn.Parameter(torch.ones(stage_weights, 1, 1, 1) / stage_weights)
        else:
            self.pooling = nn.AdaptiveAvgPool1d(1)
            self.conv = nn.Conv2d(2, 1, 3, 1, 1)
        if cross_layer:
            new_dim = int(dim * 15 / 8) if self.backbone_type == 'hier' else int(dim * 4)
            self.norm = nn.LayerNorm(new_dim)
            self.head = nn.Linear(new_dim, num_classes)
            wss_input_dim = new_dim
        else:
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, num_classes)
            wss_input_dim = dim
        self.head_drop = nn.Dropout(head_drop)
        self.show = nn.Identity()

        # WSS
        self.use_wss = use_wss
        self.wss_select_ratio = wss_select_ratio
        self.loss_sel_weight = loss_sel_weight
        self.loss_flat_weight = loss_flat_weight
        if self.use_wss:
            self.wss_classifier = nn.Linear(wss_input_dim, num_classes)

        # CRF
        self.use_crf = use_wss if use_crf is None else use_crf
        self.use_cam = use_cam
        self.crf_ratio = 0.3
        if self.use_crf:
            self.crf_layer = nn.TransformerEncoderLayer(
                d_model=wss_input_dim,
                nhead=8,
                dim_feedforward=wss_input_dim * 2,
                dropout=0.1,
                batch_first=True
            )
            self.crf_norm = nn.LayerNorm(wss_input_dim)
            self.crf_head = nn.Linear(wss_input_dim, num_classes)
            self.crf_alpha = nn.Parameter(torch.tensor(0.5))

        self.apply(self.init_weights)
        self.backbone = backbone
        self.assess = False
        self.save_feature = None
        self.count = 0
        self.cached_wss_scores = None

    def compute_wss_scores(self, x_normed):
        point_logits = self.wss_classifier(x_normed)  # [B, N, num_classes]
        probs = torch.softmax(point_logits, dim=-1)    # [B, N, num_classes]
        max_probs, _ = torch.max(probs, dim=-1)        # [B, N]
        return max_probs, point_logits

    def wss_select(self, point_logits, max_probs, N):
        _, ranks = torch.sort(max_probs, dim=-1, descending=True)
        num_sel = max(1, int(N * self.wss_select_ratio))
        sel_idx = ranks[:, :num_sel]
        drop_idx = ranks[:, num_sel:]
        B = point_logits.shape[0]
        sel_logits = torch.stack([point_logits[b][sel_idx[b]] for b in range(B)])
        drop_logits = torch.stack([point_logits[b][drop_idx[b]] for b in range(B)])
        return sel_logits, drop_logits

    def feature_weights_pooling(self, x, feature_weights):
        if self.assess:
            os.makedirs(f'visualize2/feature_weights/', exist_ok=True)
            torch.save(x, 'visualize2/feature_weights/tobacco2_x.pt')
            torch.save(feature_weights, 'visualize2/feature_weights/tobacco2_weights.pt')

        if hasattr(self, 'stage_mix'):
            # feature_weights: [4, B, N, 1]
            mix = torch.clamp(self.stage_mix, 0, 1)
            mix = mix / (mix.sum(dim=-1, keepdim=True) + 1e-8)

            # feature_weights [4, B, N, 1] -> [4, B*N]
            B, N = feature_weights.shape[1], feature_weights.shape[2]
            fw = feature_weights.squeeze(-1).reshape(4, B * N)  # [4, B*N]
            #mixed_fw[i] = sum_j(mix[i,j] * fw[j])
            mixed_fw = mix @ fw  # [4, B*N]
            mixed_fw = mixed_fw.reshape(4, B, N, 1)  # [4, B, N, 1]

            sum_feature_weights = mixed_fw.mean(0)  # [B, N, 1]
        else:
            sum_feature_weights = (feature_weights * self.pooling_weights).sum(0)

        sum_feature_weights = sum_feature_weights / sum_feature_weights.sum(-2).unsqueeze(-1)
        x = x @ sum_feature_weights
        return x, sum_feature_weights

    def init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(self.head.weight, 0)
        nn.init.constant_(self.head.bias, 0)

    def normalize_cam(self, grad):
        min, _ = grad.min(-1, keepdim=True)
        grad = grad - min
        grad = grad / (1e-8 + grad.sum(-1, keepdim=True))
        return grad

    def flops(self):
        flops = 0
        flops += self.backbone.flops()
        flops += self.block.flops()
        flops -= self.dim * self.input_size[0] * self.input_size[0]
        flops -= self.dim * self.input_size[0] * self.input_size[0]
        flops += self.dim * 15 / 8 * self.input_size[0] * self.input_size[0]
        flops += self.dim * self.input_size[0] * self.input_size[0]
        flops += self.dim * 15 / 8 * self.num_classes
        return flops

    def forward(self, x, label=None):
        x = self.backbone(x)

        current_wss = None
        if self.cached_wss_scores is not None:
            B_current = x[-1].shape[0] if isinstance(x, list) else x.shape[0]
            if self.cached_wss_scores.shape[0] == B_current:
                current_wss = self.cached_wss_scores

        x, feature_weights = self.block(x, current_wss)
        featmap = x

        x = self.norm(x)
        x_normed = x

        point_logits = None
        max_probs = None
        if self.use_wss:
            max_probs, point_logits = self.compute_wss_scores(x_normed)
            if self.count > 500:
                self.cached_wss_scores = max_probs.detach()

        x = self.head_drop(x)

        if self.fwp:
            x, sum_feature_weights = self.pooling(x.transpose(-2, -1), feature_weights)
            x = x.flatten(1)
            sum_feature_weights = sum_feature_weights.squeeze(-1)
        else:
            x = self.pooling(x.transpose(-2, -1)).flatten(1)

        self.save_feature = x
        x = self.head(x)
        # CRF
        crf_logit = None
        if self.use_crf and self.count > 500 and max_probs is not None:
            B, N, C = x_normed.shape
            k = max(1, int(N * self.crf_ratio))
            # top-k
            topk_idx = max_probs.topk(k, dim=-1).indices  # [B, k]
            crf_tokens = torch.stack(
                [x_normed[b][topk_idx[b]] for b in range(B)]
            )  # [B, k, C]
            # CRF Transformer
            crf_out = self.crf_layer(crf_tokens)       # [B, k, C]
            crf_out = self.crf_norm(crf_out)
            topk_scores = max_probs.topk(k, dim=-1).values  # [B, k]
            topk_weights = F.softmax(topk_scores, dim=-1).unsqueeze(-1)  # [B, k, 1]
            crf_feat = (crf_out * topk_weights).sum(dim=1)  # [B, C]
            crf_logit = self.crf_head(crf_feat)        # [B, num_classes]
            x = x + torch.clamp(self.crf_alpha, 0, 1) * crf_logit
        if self.training and label is not None and self.mixup <= 0:
            loss_ce = 0
            loss_cam = 0
            loss_sel = 0
            loss_flat = 0

            loss_ce = self.ce(x, label)
            # CRF loss
            if crf_logit is not None:
                loss_crf = self.ce(crf_logit, label)
                loss_ce = loss_ce + 0.5 * loss_crf

            # WSS loss
            if self.use_wss and self.count > 500 and point_logits is not None:
                B, N, _ = x_normed.shape
                sel_logits, drop_logits = self.wss_select(point_logits, max_probs, N)
                loss_sel = self.ce(sel_logits.mean(dim=1), label)
                drop_probs = torch.softmax(drop_logits, dim=-1)
                max_drop_probs = drop_probs.max(dim=-1)[0]
                loss_flat = max_drop_probs.mean()
                loss_ce = loss_ce + self.loss_sel_weight * loss_sel + self.loss_flat_weight * loss_flat

            if self.training:
                self.count += 1

            if self.fwp and self.use_cam:
                grad = torch.autograd.grad(loss_ce, featmap, torch.ones_like(loss_ce), True)[0].detach()
                gradcam = self.activation((featmap.detach() * grad.mean(1, keepdim=True)).sum(dim=-1))
                gradcam = self.normalize_cam(gradcam).detach()
                if self.assess:
                    os.makedirs(f'visualize2/feature_weights/', exist_ok=True)
                    torch.save(gradcam, 'visualize2/feature_weights/tobacco2_gradcam.pt')
                loss_cam = self.dis(sum_feature_weights, gradcam).mean()
            else:
                loss_cam = torch.tensor(0., device=x.device)
            loss = [loss_ce + loss_cam, loss_ce, loss_cam]
            return x, loss
        else:
            if self.use_wss:
                max_probs, _ = self.compute_wss_scores(x_normed)
                self.cached_wss_scores = max_probs.detach()
                if self.use_crf and max_probs is not None:
                    B, N, C = x_normed.shape
                    k = max(1, int(N * self.crf_ratio))
                    topk_idx = max_probs.topk(k, dim=-1).indices
                    crf_tokens = torch.stack(
                        [x_normed[b][topk_idx[b]] for b in range(B)]
                    )
                    crf_out = self.crf_layer(crf_tokens)
                    crf_out = self.crf_norm(crf_out)
                    topk_scores = max_probs.topk(k, dim=-1).values
                    topk_weights = F.softmax(topk_scores, dim=-1).unsqueeze(-1)
                    crf_feat = (crf_out * topk_weights).sum(dim=1)
                    crf_logit = self.crf_head(crf_feat)
                    x = x + torch.clamp(self.crf_alpha, 0, 1) * crf_logit
            return x


class CrossScaleAggregator(nn.Module):
    def __init__(self, dim, input_size, parts_ratio=1, num_heads=4, att_drop=0.2, parts_drop=0.2,
                 pos=True, parts_base=0., cross_layer=False, backbone_type='hier'):
        super().__init__()
        self.input_size = input_size
        self.cross_layer = cross_layer
        self.num_parts = dim // parts_ratio
        if self.cross_layer:
            self.norm_list = nn.ModuleList()
            self.parts_generation_list = nn.ModuleList()
            self.mpsa_list = nn.ModuleList()
            stage_scale_list = [8, 4, 2, 1] if backbone_type == 'hier' else [1, 1, 1, 1]
            num_parts_list = [dim // (stage_scale_list[0] * parts_ratio),
                              dim // (stage_scale_list[1] * parts_ratio),
                              dim // (stage_scale_list[2] * parts_ratio),
                              dim // (stage_scale_list[3] * parts_ratio)]

            for stage, parts in zip(stage_scale_list, num_parts_list):
                self.norm_list.append(nn.LayerNorm(dim // stage))
                self.parts_generation_list.append(
                    ConfidenceGuidedSampler(dim // stage, (input_size[0] * stage, input_size[1] * stage),
                                 parts, pos))
                self.mpsa_list.append(RegionAttentionModule(dim // stage, dim, input_size, parts,
                                                            dim // num_heads, parts_base,
                                                            att_drop, parts_drop))
        else:
            self.norm = nn.LayerNorm(dim)
            self.parts_generation = ConfidenceGuidedSampler(dim, input_size, self.num_parts, pos)
            self.mpsa = RegionAttentionModule(dim, dim, input_size, self.num_parts, dim // num_heads, parts_base)
        self.activation = nn.GELU()

        self.stage_scale_list = [8, 4, 2, 1] if cross_layer else [1]
        if cross_layer:
            self.wss_expand_layers = nn.ModuleList([
                nn.Linear(1, 4, bias=False),
                nn.Linear(1, 4, bias=False),
                nn.Linear(1, 4, bias=False),
            ])
            for layer in self.wss_expand_layers:
                nn.init.constant_(layer.weight, 0.25)
        # if self.cross_layer:
        #     self.ffcm_list = nn.ModuleList([
        #         HighFrequencyDetailComplement(dim // stage)
        #         for stage in stage_scale_list
        #     ])
        if self.cross_layer:
            self.ffcm_list = nn.ModuleList([
                HighFrequencyDetailComplement(dim // stage)
                for stage in stage_scale_list
            ])
            self.vein_extractor = VeinResponseExtractor(dim // stage_scale_list[0])

    def flops(self):
        flops = 0
        if self.cross_layer:
            for norm, part_generation, mpsa in zip(self.norm_list, self.parts_generation_list, self.mpsa_list):
                flops += part_generation.flops()
                flops += mpsa.flops()
        return flops

    def forward(self, x, wss_scores=None):
        if self.cross_layer:
            out_list, feature_weights_list = [], []
            
            # Step1: FHC高频补偿
            for i in range(4):
                x[i] = self.norm_list[i](x[i])
                x[i] = self.ffcm_list[i](x[i])
            
            # Step2: 在最浅层提取叶脉响应图
            vein_map = self.vein_extractor(x[0])  # [B, N_stage1]
            #torch.save(vein_map.detach(), 'visualize3/vein_map.pt')
            
            # Step3: 将叶脉响应图下采样到各阶段尺寸，融合wss_scores
            for i in range(4):
                B, N_i = x[i].shape[0], x[i].shape[1]
                N_stage1 = vein_map.shape[1]
                
                if N_i != N_stage1:
                    H_stage1 = int(math.sqrt(N_stage1))
                    H_i = int(math.sqrt(N_i))
                    vein_2d = vein_map.reshape(B, 1, H_stage1, H_stage1)
                    # 用bilinear插值替换adaptive_avg_pool2d，有确定性CUDA实现
                    vein_2d = F.interpolate(
                        vein_2d, size=(H_i, H_i),
                        mode='bilinear', align_corners=False
                    )
                    stage_vein = vein_2d.reshape(B, N_i)
                else:
                    stage_vein = vein_map
                
                # 融合叶脉先验与wss置信度
                if wss_scores is not None:
                    B2, N_last = wss_scores.shape
                    if N_i != N_last:
                        H_last = int(math.sqrt(N_last))
                        H_i2 = int(math.sqrt(N_i))
                        scale = H_i2 // H_last
                        expand_steps = int(math.log2(scale))
                        stage_wss = wss_scores
                        cur_H = H_last
                        for step in range(expand_steps):
                            layer_idx = 3 - expand_steps + step
                            w = stage_wss.unsqueeze(-1)
                            w = self.wss_expand_layers[layer_idx](w)
                            w = rearrange(w, 'b (h w) (p1 p2) -> b (h p1 w p2)',
                                        h=cur_H, w=cur_H, p1=2, p2=2)
                            stage_wss = w
                            cur_H = cur_H * 2
                    else:
                        stage_wss = wss_scores
                    combined_scores = 0.5 * stage_vein + 0.5 * stage_wss
                else:
                    combined_scores = stage_vein

                parts = self.parts_generation_list[i](x[i], combined_scores)
                out, feature_weights = self.mpsa_list[i](x[-1], parts)
                out_list.append(out)
                feature_weights_list.append(feature_weights)
            
            out = torch.cat(out_list, dim=-1)
            feature_weights = torch.stack(feature_weights_list, dim=0)
            x = self.activation(out)
        else:
            x = x[-1]
            x = self.norm(x)
            parts = self.parts_generation(x, None)
            out, feature_weights = self.mpsa(x, parts)
            x = self.activation(out)
        return x, feature_weights


class RegionAttentionModule(nn.Module):
	def __init__(self, dim, query_dim, query_size, num_parts=512, heads_dim=4, parts_base=0.,
	             att_drop=0.2, parts_drop=0.2):
		super().__init__()
		self.q = nn.Linear(query_dim, dim)
		self.kv = nn.Linear(dim, dim * 2)
		self.num_parts = num_parts
		self.num_heads = dim // heads_dim
		self.query_dim = query_dim
		self.parts_base = parts_base
		self.parts_drop = int(self.num_parts * parts_drop)
		self.dim = dim
		if self.parts_base:
			self.parts_base_num = int(self.num_parts * self.parts_base)
			self.learnable_parts = nn.Parameter(torch.randn((1, self.parts_base_num, dim)))
			self.num_parts = self.num_parts + self.parts_base_num
			torch.nn.init.kaiming_normal_(self.learnable_parts)
		self.parts_attention = RegionChannelAttention(self.num_parts - self.parts_drop)
		self.scale = heads_dim ** -0.5
		self.atten_pos = nn.Parameter(torch.zeros((1, self.num_heads, query_size[0] * query_size[1],
		                                           self.num_parts - self.parts_drop)))
		self.softmax = nn.Softmax(dim=-1)
		self.softmax2 = nn.Softmax(dim=-2)
		self.weights_scale = nn.Parameter(torch.tensor(0.1))
		self.o = nn.Linear(dim, dim)
		self.dropout = nn.Dropout(att_drop)
		self.attn_drop = att_drop

	def flops(self):
		flops = 0
		# Q projection
		flops += self.num_tokens * self.dim * self.dim
		# KV projection
		flops += self.parts_drop * self.query_dim * self.dim
		# Parts Attention
		flops += self.parts_attention.flops()
		# Attention Map
		flops += self.parts_drop * self.dim * self.num_tokens
		# V
		flops += self.parts_drop * self.num_tokens * self.dim
		# Add Learnable Bias
		flops += self.num_heads * self.num_parts * self.num_tokens
		# Feature Weights
		flops += self.parts_drop * self.num_tokens
		# Enhance Feature Map
		flops += self.num_tokens * self.dim
		# O
		flops += self.dim * self.dim * self.num_tokens
		return flops


	def forward(self, x, parts):
		B, N, C = x.shape
		self.num_tokens = N
		if self.parts_base:
			learnable_parts = self.learnable_parts.expand(B, -1, -1)
			parts = torch.cat((parts, learnable_parts), dim=1)

		if self.parts_drop:
			parts_index = torch.randperm(self.num_parts)
			remained = parts_index[self.parts_drop:]
			parts = parts[:, remained]
		# atten_pos = self.atten_pos[:, :, :, remained]
		# parts_attention = parts_attention[:,:,:, remained]
		# print(parts.shape)

		q = rearrange(self.q(x), 'b n (h hc) -> b h n hc', h=self.num_heads)
		kv = rearrange(self.kv(parts), 'b p (kv h hc) -> kv b h p hc', kv=2, h=self.num_heads)
		k, v = kv[0], kv[1]

		parts_attention = self.parts_attention(parts)
		attention_weights = (q @ k.transpose(-2, -1).contiguous()) * self.scale
		attention_weights = attention_weights + self.atten_pos

		# # Drop Key
		# if self.training:
		# 	m_r = torch.ones_like(attention_weights) * self.attn_drop
		# 	attention_weights = attention_weights + torch.bernoulli(m_r) * -1e12

		attention_score = self.softmax(attention_weights)


		# Drop Attention
		attention_score = self.dropout(attention_score)

		x = rearrange(attention_score @ v, 'b h n hc -> b n (h hc)')
		# x = rearrange(attention_score @ (v+self.weights_scale*parts_attention.reshape(B,1,-1,1)), 'b h n hc -> b n (h hc)')
		feature_weights = self.softmax2(attention_weights).mean(1) @ parts_attention.reshape(B, -1, 1)

		feature_weights = (feature_weights - feature_weights.min()) / (feature_weights.max() - feature_weights.min())
		x = x + feature_weights * self.weights_scale
		x = self.o(x)

		return x, feature_weights


class RegionChannelAttention(nn.Module):
	def __init__(self, num_parts):
		super().__init__()
		self.gap = nn.AdaptiveAvgPool1d(1)
		self.conv1 = nn.Conv2d(num_parts, num_parts, 1)
		self.conv2 = nn.Conv2d(num_parts, num_parts, 1)
		self.ln = nn.LayerNorm([num_parts, 1, 1])
		self.activation = nn.GELU()
		self.standardize = nn.Sigmoid()

	def flops(self):
		flops = 0
		# GAP
		flops += self.Cr * self.C
		# Conv1
		flops += self.Cr * self.Cr
		# LN + Act + Sigmoid
		flops += 2 * self.Cr
		# Conv2
		flops += self.Cr * self.Cr
		return flops



	def forward(self, x):
		B, Cr, C = x.shape
		self.Cr,self.C = Cr, C
		x = self.gap(x).unsqueeze(-1)
		x = self.conv1(x)
		x = self.ln(x)
		x = self.activation(x)
		x = self.conv2(x)
		x = self.standardize(x).reshape(B, 1, 1, Cr)  # (B,1,1,C/r)
		return x


class ConfidenceGuidedSampler(nn.Module):
    def __init__(self, dim, input_size, num_parts, pos=True):
        super().__init__()
        self.pos = pos
        self.linear = nn.Linear(dim, num_parts)
        self.dim = dim
        self.num_parts = num_parts
        self.part_pos = nn.Parameter(torch.zeros((1, input_size[0] * input_size[1], num_parts)))
        self.softmax = nn.Softmax(dim=-1)
        self.activation = nn.GELU()
        self.assess = False

        self.wss_gate_scale = nn.Parameter(torch.tensor(0.1))

    def flops(self):
        flops = 0
        flops += self.num_parts * self.dim * self.dim
        flops += self.num_parts * self.num_tokens * self.dim
        return flops

    def forward(self, x, wss_scores=None):
        B, N, C = x.shape
        self.num_tokens = N
        parts = self.linear(x)
        parts = self.activation(parts)
        if self.pos:
            parts = parts + self.part_pos

        # sample_map: [B, num_parts, N]
        sample_map = self.softmax(rearrange(parts, 'b hw cr -> b cr hw'))

        if wss_scores is not None:
            # wss_scores: [B, N] -> [B, 1, N]
            wss_weight = wss_scores.unsqueeze(1)  # [B, 1, N]
            wss_min = wss_weight.min(dim=-1, keepdim=True)[0]
            wss_max = wss_weight.max(dim=-1, keepdim=True)[0]
            wss_weight = (wss_weight - wss_min) / (wss_max - wss_min + 1e-8)
            sample_map = sample_map * (1 + self.wss_gate_scale * wss_weight)
            sample_map = sample_map / (sample_map.sum(dim=-1, keepdim=True) + 1e-8)

        x = sample_map @ x  # [B, num_parts, C]

        if self.assess:
            os.makedirs(f'visualize2/sampling_map/map_file/', exist_ok=True)
            if sample_map.shape[-1] == 9216:
                torch.save(sample_map, 'visualize2/sampling_map/map_file/part_sample_1.pt')
            elif sample_map.shape[-1] == 2304:
                torch.save(sample_map, 'visualize2/sampling_map/map_file/part_sample_2.pt')
            elif sample_map.shape[-1] == 576:
                torch.save(sample_map, 'visualize2/sampling_map/map_file/part_sample_3.pt')
            elif sample_map.shape[-1] == 144:
                torch.save(sample_map, 'visualize2/sampling_map/map_file/part_sample_4.pt')
        return x


def format_reverse(x):
	if isinstance(x, (list, tuple)):
		conv_in = False if len(x[0].shape) == 3 else True
		if conv_in:
			res = [rearrange(x0, 'b c h w -> b (h w) c') for x0 in x]
		else:
			print(x[0].shape)
			h = int(math.sqrt(x[0].shape[-2]))
			res = [rearrange(x0, 'b (h w) c -> b c h w', h=h) for x0 in x]
	else:
		conv_in = False if len(x.shape) == 3 else True
		if conv_in:
			res = rearrange(x, 'b c h w -> b (h w) c')
		else:
			h = int(math.sqrt(x[0].shape[-2]))
			res = rearrange(x, 'b (h w) c -> b c h w', h=h)
	return res