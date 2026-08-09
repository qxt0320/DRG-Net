import sys
from timm.data import Mixup
from torch.utils.data import DataLoader, RandomSampler, DistributedSampler, SequentialSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from settings.setup_functions import get_world_size
from utils.dataset import *
import torch
import copy
from torch.utils.data import random_split
from collections import defaultdict

def build_transforms(config):
	resize = int(config.data.img_size / 0.75)
	normalized_info = normalized()
	if config.data.no_crop:
		train_base = [transforms.Resize(config.data.img_size, InterpolationMode.BICUBIC),
		              transforms.RandomHorizontalFlip()]
		test_base = [transforms.Resize(config.data.img_size, InterpolationMode.BICUBIC),
		             transforms.CenterCrop(config.data.img_size)]
	else:
		train_base = [transforms.Resize((config.data.resize, config.data.resize), InterpolationMode.BICUBIC),
		              transforms.RandomHorizontalFlip()]
		test_base = [transforms.Resize((config.data.resize, config.data.resize), InterpolationMode.BICUBIC),
		             transforms.CenterCrop(config.data.img_size)]
	to_tensor = [transforms.ToTensor(),
	             transforms.Normalize(normalized_info['standard'][:3],
	                                  normalized_info['standard'][3:])]

	if config.data.blur > 0:
		train_base += [
			transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5))], p=config.data.blur),
			transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=config.data.blur)]
	if config.data.color > 0:
		train_base += [transforms.ColorJitter(config.data.color, config.data.color, config.data.color, config.data.hue)]
	if config.data.rotate > 0:
		train_base += [transforms.RandomRotation(config.data.rotate, InterpolationMode.BICUBIC)]
	if config.data.autoaug:
		train_base += [transforms.AutoAugment(interpolation=InterpolationMode.BICUBIC)]
	train_base += [transforms.RandomCrop(config.data.img_size, padding=config.data.padding)]

	train_transform = transforms.Compose([*train_base, *to_tensor])
	test_transform = transforms.Compose([*test_base, *to_tensor])
	return train_transform, test_transform

SFTD_2024_ROOT = r'/home/ubuntu/qxt/2024'
FFTD_2023_ROOTS = [r'/home/ubuntu/qxt/2022', r'/home/ubuntu/qxt/2023']
def build_loader(config):
	train_transform, test_transform = build_transforms(config)

	train_set, test_set, num_classes = None, None, None

	if config.data.dataset == 'tobacco':
		full_set = Tobacco(root=r'/home/ubuntu/qxt/2024', transform=train_transform)
		num_classes = 9
		total = len(full_set)
		train_size = int(total * 0.7)
		test_size = total - train_size
		train_set, test_set = random_split(
			full_set,
			[train_size, test_size],
			generator=torch.Generator().manual_seed(42)
		)
		test_set.dataset = copy.deepcopy(full_set)
		test_set.dataset.transform = test_transform
	
	# if config.data.dataset == 'tobacco':
	# 	full_set = Tobacco2(root=r'/home/ubuntu/qxt', transform=train_transform)
	# 	num_classes = len(full_set.classes)
	# 	print(f'tobacco2 共 {num_classes} 类，{len(full_set)} 张图片')
	# 	train_indices, test_indices = split_by_class(full_set, train_ratio=0.7, seed=42)
	# 	test_full_set = copy.deepcopy(full_set)
	# 	test_full_set.transform = test_transform
	# 	train_set = torch.utils.data.Subset(full_set, train_indices)
	# 	test_set = torch.utils.data.Subset(test_full_set, test_indices)

	elif config.data.dataset == 'tobacco_2023_7cls':
		full_set = SharedClassSubset(FFTD_2023_ROOTS, SHARED_CLASSES, transform=train_transform)
		num_classes = len(SHARED_CLASSES)
		train_indices, test_indices = split_by_class(full_set, train_ratio=0.7, seed=42)
		train_set = torch.utils.data.Subset(full_set, train_indices)
		test_full = copy.deepcopy(full_set)
		test_full.transform = test_transform
		test_set = torch.utils.data.Subset(test_full, test_indices)

	elif config.data.dataset == 'tobacco_2024_7cls':
		# 域内基线：2024SFTD 共享7类，域内 7:3 划分 → Acc_2024-in
		full_set = SharedClassSubset(SFTD_2024_ROOT, SHARED_CLASSES, transform=train_transform)
		num_classes = len(SHARED_CLASSES)
		train_indices, test_indices = split_by_class(full_set, train_ratio=0.7, seed=42)
		train_set = torch.utils.data.Subset(full_set, train_indices)
		test_full = copy.deepcopy(full_set)
		test_full.transform = test_transform
		test_set = torch.utils.data.Subset(test_full, test_indices)

	elif config.data.dataset == 'tobacco_cross_2023to2024_7cls':
		# 零样本跨域：2023FFTD(7类) 全量训练 → 2024SFTD(7类) 全量测试，不做任何目标域微调 → Acc_2023→2024
		num_classes = len(SHARED_CLASSES)
		train_set = SharedClassSubset(FFTD_2023_ROOTS, SHARED_CLASSES, transform=train_transform)
		test_set = SharedClassSubset(SFTD_2024_ROOT, SHARED_CLASSES, transform=test_transform)

	elif config.data.dataset == 'tobacco_cross_2024to2023_7cls':
		# 反向迁移：2024SFTD(7类) 全量训练 → 2023FFTD(7类) 全量测试，不做任何目标域微调 → Acc_2024→2023
		num_classes = len(SHARED_CLASSES)
		train_set = SharedClassSubset(SFTD_2024_ROOT, SHARED_CLASSES, transform=train_transform)
		test_set = SharedClassSubset(FFTD_2023_ROOTS, SHARED_CLASSES, transform=test_transform)

	num_workers = 0 if sys.platform == 'win32' else 16
	if config.local_rank == -1:
		train_sampler = RandomSampler(train_set)
		test_sampler = SequentialSampler(test_set)
	else:
		train_sampler = DistributedSampler(train_set, num_replicas=get_world_size(),
		                                   rank=config.local_rank, shuffle=True)
		test_sampler = DistributedSampler(test_set)
	train_loader = DataLoader(train_set, sampler=train_sampler, batch_size=config.data.batch_size,
	                          num_workers=num_workers, drop_last=True, pin_memory=True)
	test_loader = DataLoader(test_set, sampler=test_sampler, batch_size=config.data.batch_size,
	                         num_workers=num_workers, shuffle=False, drop_last=False, pin_memory=True)

	mixup_fn = None
	mixup_active = config.data.mixup > 0. or config.data.cutmix > 0.
	if mixup_active:
		mixup_fn = Mixup(
			mixup_alpha=config.data.mixup, cutmix_alpha=config.data.cutmix,
			label_smoothing=config.model.label_smooth, num_classes=num_classes)

	return train_loader, test_loader, num_classes, len(train_set), len(test_set), mixup_fn


def normalized():
	normalized_info = dict()
	normalized_info['standard'] = (0.485, 0.456, 0.406, 0.229, 0.224, 0.225)
	return normalized_info

def split_by_class(dataset, train_ratio=0.7, seed=42):
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(dataset.samples):
        class_indices[label].append(idx)
    
    train_indices = []
    test_indices = []
    
    rng = np.random.default_rng(seed)
    for label, indices in class_indices.items():
        indices = rng.permutation(indices).tolist()
        split = int(len(indices) * train_ratio)
        train_indices.extend(indices[:split])
        test_indices.extend(indices[split:])
    
    return train_indices, test_indices
