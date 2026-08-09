import json
from os.path import join
from typing import Union, Sequence
from pathlib import Path
from typing import Tuple
import PIL
import numpy as np
import pandas as pd
import scipy
from PIL import Image
from scipy import io
from torch.utils.data import Dataset
from torchvision.datasets import VisionDataset
from torchvision.datasets.folder import default_loader
from torchvision.datasets.utils import *
import os


class Tobacco(VisionDataset):
    def __init__(self, root, transform=None, target_transform=None):
        super(Tobacco, self).__init__(root, transform=transform, target_transform=target_transform)
        self.loader = default_loader

        self.classes = sorted(entry.name for entry in os.scandir(root) if entry.is_dir())
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.samples = self.make_dataset(root, self.class_to_idx)

    def make_dataset(self, directory, class_to_idx):
        instances = []
        for class_name in sorted(os.listdir(directory)):
            class_path = os.path.join(directory, class_name)
            if not os.path.isdir(class_path):
                continue
            for fname in os.listdir(class_path):
                path = os.path.join(class_path, fname)
                if os.path.isfile(path):
                    instances.append((path, class_to_idx[class_name]))
        return instances

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.loader(path)
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return image, target

    def __len__(self):
        return len(self.samples)

class Tobacco2(VisionDataset):
    def __init__(self, root, transform=None, target_transform=None):
        super(Tobacco2, self).__init__(root, transform=transform, target_transform=target_transform)
        self.loader = default_loader
        year_dirs = [os.path.join(root, '2022'), os.path.join(root, '2023')]
        all_classes = set()
        for year_dir in year_dirs:
            if os.path.isdir(year_dir):
                for entry in os.scandir(year_dir):
                    if entry.is_dir():
                        all_classes.add(entry.name)
        
        self.classes = sorted(all_classes)
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.samples = self.make_dataset(year_dirs, self.class_to_idx)

    def make_dataset(self, year_dirs, class_to_idx):
        instances = []
        for year_dir in year_dirs:
            if not os.path.isdir(year_dir):
                continue
            for class_name in sorted(os.listdir(year_dir)):
                class_path = os.path.join(year_dir, class_name)
                if not os.path.isdir(class_path):
                    continue
                if class_name not in class_to_idx:
                    continue
                for fname in os.listdir(class_path):
                    path = os.path.join(class_path, fname)
                    if os.path.isfile(path):
                        instances.append((path, class_to_idx[class_name]))
        return instances

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.loader(path)
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return image, target

    def __len__(self):
        return len(self.samples)

SHARED_CLASSES = ['B1F', 'B2F', 'B3F', 'C2F', 'C3F', 'C4F', 'X2F']
class SharedClassSubset(VisionDataset):
    def __init__(self, roots, shared_classes=SHARED_CLASSES, transform=None, target_transform=None):
        roots = roots if isinstance(roots, (list, tuple)) else [roots]
        super().__init__(roots[0], transform=transform, target_transform=target_transform)
        self.loader = default_loader
        self.roots = roots
        self.classes = list(shared_classes)  # 固定顺序，两个域共用同一份 class_to_idx
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = self.make_dataset()

    def make_dataset(self):
        instances = []
        for root in self.roots:
            if not os.path.isdir(root):
                continue
            for class_name in sorted(os.listdir(root)):
                if class_name not in self.class_to_idx:
                    continue  # 跳过非共享类别（如2023独有的B4F/CX2K/X3F/X4F，2024独有的C1F/X1F）
                class_path = os.path.join(root, class_name)
                if not os.path.isdir(class_path):
                    continue
                for fname in sorted(os.listdir(class_path)):
                    path = os.path.join(class_path, fname)
                    if os.path.isfile(path):
                        instances.append((path, self.class_to_idx[class_name]))
        return instances

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.loader(path)
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return image, target

    def __len__(self):
        return len(self.samples)