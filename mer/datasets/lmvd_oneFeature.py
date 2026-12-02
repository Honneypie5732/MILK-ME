from pathlib import Path
from typing import Union, Optional

import pandas as pd
import torch
from torch.utils import data
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random

class LMVD(data.Dataset):
    def __init__(
        self, root: Union[str, Path], fold: str="", 
        gender: str="both", transform=None, target_transform=None, aug=False, train=True
    ):
        self.root = root if isinstance(root, Path) else Path(root)
        self.fold = fold
        self.gender = gender
        self.transform = transform
        self.target_transform = target_transform
        self.aug = aug
        self.train = train

        self.features = []
        self.labels = []

        csv_df = pd.read_csv(self.root / "data_apex.csv",sep=";")
        for idx, sample in csv_df.iterrows():
                if self.is_sample(sample):
                    s_id = sample['subject'] +'_'+ sample['clip']
                    data = sample['data'][:-7].upper()
                    if 'index' in s_id:
                        continue
                    s_label = int(sample['label'])
                    self.labels.append(s_label)

                    featuresZip_path = self.root / f'{data}_EXPR_opfeatures' / f"{s_id}.npz" 
                    featuresZip = np.load(featuresZip_path, allow_pickle=True)
                    arcface_features = featuresZip['select_arcface_features.npy']
                    affecnet8_features=featuresZip['select_affecnet8_features.npy']
                    opu_features=featuresZip['select_opu_features.npy']
                    opv_features=featuresZip['select_opv_features.npy']
                    ope_features=featuresZip['select_ope_features.npy']

                    #归一化
                    arcface_features = (arcface_features - arcface_features.min(axis=0)) / (arcface_features.max(axis=0) - arcface_features.min(axis=0))
                    eps = 1e-8                    
                    affecnet8_features = (affecnet8_features - affecnet8_features.min(axis=0)) / (
                        affecnet8_features.max(axis=0) - affecnet8_features.min(axis=0) + eps
                    )

                    opu_features = (opu_features - opu_features.min(axis=0)) / (opu_features.max(axis=0) - opu_features.min(axis=0))
                    opv_features = (opv_features - opv_features.min(axis=0)) / (opv_features.max(axis=0) - opv_features.min(axis=0))
                    ope_features = (ope_features - ope_features.min(axis=0)) / (ope_features.max(axis=0) - ope_features.min(axis=0))

                    feature = ope_features.astype(np.float32)
                    # feature = opv_features.astype(np.float32)

                    self.features.append(feature)

                    if self.aug and self.train:
                        t_length = feature.shape[0]
                        for i in range(5):# if s_label==0 else 4
                            f_length = int(random.random()*t_length)
                            if f_length<400:
                                continue
                            t_start = random.randint(1, t_length-f_length)
                            self.labels.append(s_label)
                            self.features.append(feature[t_start:t_start+f_length,:])
                            # print(feature[t_start:t_start+f_length,:].shape)

        # print(f"ALL:{len(self.labels)}, Positive:{np.sum(self.labels)}, Negative:{len(self.labels)-np.sum(self.labels)}")

    def is_sample(self, sample) -> bool:
        fold = sample['subject']#subject
        if self.train:
            return fold != self.fold
        return fold == self.fold


    def __getitem__(self, i: int):
        # i = random.randint(0, len(self.labels)-1)
        feature = self.features[i]
        label = self.labels[i]
        if self.transform is not None:
            print("Transform 1")
            feature = self.transform(feature)
        if self.target_transform is not None:
            print("Transform 2")
            label = self.target_transform(label)
        return feature, label

    def __len__(self):
        return len(self.labels)


def _collate_fn(batch):
    # 用于将 batch 中的样本拼接成一个矩阵，填充不等长的样本
    features, labels = zip(*batch)
    padded_features = pad_sequence(
        [torch.from_numpy(f) for f in features], batch_first=True
    )#每个样本的序列都被填充至与最长样本相同
    padding_mask = (padded_features.sum(dim=-1) != 0).long()# 生成填充掩码
    labels = torch.tensor(labels)
    return padded_features, labels, padding_mask


def get_onelmvd_dataloader(
    root: Union[str, Path], fold: str="", batch_size: int=8, 
    gender: str="both", train: bool=True,
    transform=None, target_transform=None, aug=True
):
    """Get dataloader for LMVD dataset.

    Args:
        root (Union[str, Path]): 数据集根目录。
        fold (str, 可选): 数据集划分，train/valid/test，默认 "train"。
        train (bool):训练还是测试
        batch_size (int, 可选): 批量大小，默认 8。
        gender (str, 可选): 性别划分，m/f/both，默认 both。
        transform (可选): 特征变换，默认 None。
        target_transform (可选): 标签变换，默认 None。

    Returns:
        the dataloader.
    """
    dataset = LMVD(root, fold, gender, transform, target_transform, aug, train)
    dataloader = data.DataLoader(
        dataset, batch_size=batch_size, 
        collate_fn=_collate_fn,
        shuffle=train,
    )
    return dataloader

class arcFace(data.Dataset):
    def __init__(
        self, root: Union[str, Path], fold: str="", 
        gender: str="both", transform=None, target_transform=None, aug=False, train=True
    ):
        self.root = root if isinstance(root, Path) else Path(root)
        self.fold = fold
        self.gender = gender
        self.transform = transform
        self.target_transform = target_transform
        self.aug = aug
        self.train = train

        self.features = []
        self.labels = []

        csv_df = pd.read_csv(self.root / "data_apex.csv",sep=";")
        for idx, sample in csv_df.iterrows():
                if self.is_sample(sample):
                    s_id = sample['subject'] +'_'+ sample['clip']
                    data = sample['data'][:-7].upper()
                    if 'index' in s_id:
                        continue
                    s_label = int(sample['label'])
                    self.labels.append(s_label)

                    featuresZip_path = self.root / f'{data}_EXPR_opfeatures' / f"{s_id}.npz" 
                    featuresZip = np.load(featuresZip_path, allow_pickle=True)
                    arcface_features = featuresZip['select_arcface_features.npy']
                    # affecnet8_features=featuresZip['select_affecnet8_features.npy']
                    # opu_features=featuresZip['select_opu_features.npy']
                    # opv_features=featuresZip['select_opv_features.npy']
                    # ope_features=featuresZip['select_ope_features.npy']

                    #归一化
                    arcface_features = (arcface_features - arcface_features.min(axis=0)) / (arcface_features.max(axis=0) - arcface_features.min(axis=0))
                    # eps = 1e-8                    
                    # affecnet8_features = (affecnet8_features - affecnet8_features.min(axis=0)) / (
                    #     affecnet8_features.max(axis=0) - affecnet8_features.min(axis=0) + eps
                    # )

                    # opu_features = (opu_features - opu_features.min(axis=0)) / (opu_features.max(axis=0) - opu_features.min(axis=0))
                    # opv_features = (opv_features - opv_features.min(axis=0)) / (opv_features.max(axis=0) - opv_features.min(axis=0))
                    # ope_features = (ope_features - ope_features.min(axis=0)) / (ope_features.max(axis=0) - ope_features.min(axis=0))

                    feature = arcface_features.astype(np.float32)
                    # feature = opv_features.astype(np.float32)

                    self.features.append(feature)

                    if self.aug and self.train:
                        t_length = feature.shape[0]
                        for i in range(5):# if s_label==0 else 4
                            f_length = int(random.random()*t_length)
                            if f_length<400:
                                continue
                            t_start = random.randint(1, t_length-f_length)
                            self.labels.append(s_label)
                            self.features.append(feature[t_start:t_start+f_length,:])
                            # print(feature[t_start:t_start+f_length,:].shape)

        # print(f"ALL:{len(self.labels)}, Positive:{np.sum(self.labels)}, Negative:{len(self.labels)-np.sum(self.labels)}")

    def is_sample(self, sample) -> bool:
        fold = sample['subject']#subject
        if self.train:
            return fold != self.fold
        return fold == self.fold


    def __getitem__(self, i: int):
        # i = random.randint(0, len(self.labels)-1)
        feature = self.features[i]
        label = self.labels[i]
        if self.transform is not None:
            print("Transform 1")
            feature = self.transform(feature)
        if self.target_transform is not None:
            print("Transform 2")
            label = self.target_transform(label)
        return feature, label

    def __len__(self):
        return len(self.labels)


def _collate_fn(batch):
    # 用于将 batch 中的样本拼接成一个矩阵，填充不等长的样本
    features, labels = zip(*batch)
    padded_features = pad_sequence(
        [torch.from_numpy(f) for f in features], batch_first=True
    )#每个样本的序列都被填充至与最长样本相同
    padding_mask = (padded_features.sum(dim=-1) != 0).long()# 生成填充掩码
    labels = torch.tensor(labels)
    return padded_features, labels, padding_mask

def get_arcFace_lmvd_dataloader(
    root: Union[str, Path], fold: str="", batch_size: int=8, 
    gender: str="both", train: bool=True,
    transform=None, target_transform=None, aug=True
):
    """Get dataloader for LMVD dataset.

    Args:
        root (Union[str, Path]): 数据集根目录。
        fold (str, 可选): 数据集划分，train/valid/test，默认 "train"。
        train (bool):训练还是测试
        batch_size (int, 可选): 批量大小，默认 8。
        gender (str, 可选): 性别划分，m/f/both，默认 both。
        transform (可选): 特征变换，默认 None。
        target_transform (可选): 标签变换，默认 None。

    Returns:
        the dataloader.
    """
    dataset = arcFace(root, fold, gender, transform, target_transform, aug, train)
    dataloader = data.DataLoader(
        dataset, batch_size=batch_size, 
        collate_fn=_collate_fn,
        shuffle=train,
    )
    return dataloader

class dan(data.Dataset):
    def __init__(
        self, root: Union[str, Path], fold: str="", 
        gender: str="both", transform=None, target_transform=None, aug=False, train=True
    ):
        self.root = root if isinstance(root, Path) else Path(root)
        self.fold = fold
        self.gender = gender
        self.transform = transform
        self.target_transform = target_transform
        self.aug = aug
        self.train = train

        self.features = []
        self.labels = []

        csv_df = pd.read_csv(self.root / "data_apex.csv",sep=";")
        for idx, sample in csv_df.iterrows():
                if self.is_sample(sample):
                    s_id = sample['subject'] +'_'+ sample['clip']
                    data = sample['data'][:-7].upper()
                    if 'index' in s_id:
                        continue
                    s_label = int(sample['label'])
                    self.labels.append(s_label)

                    featuresZip_path = self.root / f'{data}_EXPR_opfeatures' / f"{s_id}.npz" 
                    featuresZip = np.load(featuresZip_path, allow_pickle=True)
                    # arcface_features = featuresZip['select_arcface_features.npy']
                    affecnet8_features=featuresZip['select_affecnet8_features.npy']
                    # opu_features=featuresZip['select_opu_features.npy']
                    # opv_features=featuresZip['select_opv_features.npy']
                    # ope_features=featuresZip['select_ope_features.npy']

                    #归一化
                    # arcface_features = (arcface_features - arcface_features.min(axis=0)) / (arcface_features.max(axis=0) - arcface_features.min(axis=0))
                    eps = 1e-8                    
                    affecnet8_features = (affecnet8_features - affecnet8_features.min(axis=0)) / (
                        affecnet8_features.max(axis=0) - affecnet8_features.min(axis=0) + eps
                    )

                    # opu_features = (opu_features - opu_features.min(axis=0)) / (opu_features.max(axis=0) - opu_features.min(axis=0))
                    # opv_features = (opv_features - opv_features.min(axis=0)) / (opv_features.max(axis=0) - opv_features.min(axis=0))
                    # ope_features = (ope_features - ope_features.min(axis=0)) / (ope_features.max(axis=0) - ope_features.min(axis=0))

                    feature = affecnet8_features.astype(np.float32)
                    # feature = opv_features.astype(np.float32)

                    self.features.append(feature)

                    if self.aug and self.train:
                        t_length = feature.shape[0]
                        for i in range(5):# if s_label==0 else 4
                            f_length = int(random.random()*t_length)
                            if f_length<400:
                                continue
                            t_start = random.randint(1, t_length-f_length)
                            self.labels.append(s_label)
                            self.features.append(feature[t_start:t_start+f_length,:])
                            # print(feature[t_start:t_start+f_length,:].shape)

        # print(f"ALL:{len(self.labels)}, Positive:{np.sum(self.labels)}, Negative:{len(self.labels)-np.sum(self.labels)}")

    def is_sample(self, sample) -> bool:
        fold = sample['subject']#subject
        if self.train:
            return fold != self.fold
        return fold == self.fold


    def __getitem__(self, i: int):
        # i = random.randint(0, len(self.labels)-1)
        feature = self.features[i]
        label = self.labels[i]
        if self.transform is not None:
            print("Transform 1")
            feature = self.transform(feature)
        if self.target_transform is not None:
            print("Transform 2")
            label = self.target_transform(label)
        return feature, label

    def __len__(self):
        return len(self.labels)


def get_dan_lmvd_dataloader(
    root: Union[str, Path], fold: str="", batch_size: int=8, 
    gender: str="both", train: bool=True,
    transform=None, target_transform=None, aug=True
):
    """Get dataloader for LMVD dataset.

    Args:
        root (Union[str, Path]): 数据集根目录。
        fold (str, 可选): 数据集划分，train/valid/test，默认 "train"。
        train (bool):训练还是测试
        batch_size (int, 可选): 批量大小，默认 8。
        gender (str, 可选): 性别划分，m/f/both，默认 both。
        transform (可选): 特征变换，默认 None。
        target_transform (可选): 标签变换，默认 None。

    Returns:
        the dataloader.
    """
    dataset = dan(root, fold, gender, transform, target_transform, aug, train)
    dataloader = data.DataLoader(
        dataset, batch_size=batch_size, 
        collate_fn=_collate_fn,
        shuffle=train,
    )
    return dataloader


if __name__ == '__main__':
    train_loader = get_onelmvd_dataloader(
        "D:/FacialExpression/TCN-Trans_final/features/EXPR_Full_rawCrop_OFsamples", 
        'sub01', 2, 0, train=True
        )
    print(f"train_loader: {len(train_loader.dataset)} samples")
    valid_loader = get_onelmvd_dataloader(
        "D:/FacialExpression/TCN-Trans_final/features/EXPR_Full_rawCrop_OFsamples", 
        'sub01', 2, 0, train=False
    )  
    print(f"valid_loader: {len(valid_loader.dataset)} samples")

    b1 = next(iter(train_loader))[0]
    print(f"A train_loader batch: shape={b1.shape}, dtype={b1.dtype}")
    b2 = next(iter(valid_loader))[0]
    print(f"A valid_loader batch: shape={b2.shape}, dtype={b2.dtype}")
