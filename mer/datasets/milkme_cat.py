from pathlib import Path
from typing import Union, Optional

import pandas as pd
import torch
from torch.utils import data
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random

class MILK_nSpl(data.Dataset):
    def __init__(
        self, root: Union[str, Path], split: str="", 
        gender: str="both", transform=None, target_transform=None, aug=False, train=True
    ):
        self.root = root if isinstance(root, Path) else Path(root)
        self.csv = f'milk_annotation_subGood1031_{split}.csv'
        self.gender = gender
        self.transform = transform
        self.target_transform = target_transform
        self.aug = aug
        self.train = train

        self.features = []
        self.labels = []
        self.sample = []

        csv_df = pd.read_csv(self.root / self.csv,sep=";")
        for idx, sample in csv_df.iterrows():
            s_id = sample['subject'] +'_'+ sample['video']
            s_label = int(sample['label'])
            self.labels.append(s_label)
            self.sample.append(s_id)

            featuresZip_path = self.root / 'MILK_select_npz_features' / f"{s_id}.npz" 
            featuresZip = np.load(featuresZip_path, allow_pickle=True)
            opu_features=featuresZip["op_u_features"]
            opv_features=featuresZip["op_v_features"]
            ope_features=featuresZip["op_e_features"]

            mamba_milkmeFeature_path = self.root / 'ME_opep90feature_mamba_extractMILK_select' / f"{s_id}.npy"
            milkmeFeature = np.load(mamba_milkmeFeature_path, allow_pickle=True)

            # concat op features along the 2nd axis
            # T_v, T_a = arcface_features.shape[0], affecnet8_features.shape[0]
            # op_v, op_u, op_e = opv_features.shape[0], opu_features.shape[0], ope_features.shape[0]
            # if op_v == op_u and op_u == op_e and T_v == T_a and op_u == T_a:
            #     feature = np.concatenate(
            #         (arcface_features, affecnet8_features, opu_features, opv_features, ope_features), axis=1
            #     ).astype(np.float32)
            # else:
            #     T = min(op_v, op_u, op_e, T_v, T_a)
            #     feature = np.concatenate(
            #         (arcface_features[:T], affecnet8_features[:T], opu_features[:T], opv_features[:T], ope_features[:T]), axis=1
            #     ).astype(np.float32)

            # concat op features along the 2nd axis
            op_v, op_u, op_e, ME = opv_features.shape[0], opu_features.shape[0], ope_features.shape[0], milkmeFeature.shape[0]
            if op_v == op_u and op_u == op_e and op_e == ME:
                feature = np.concatenate(
                    (opu_features, opv_features,milkmeFeature), axis=1
                ).astype(np.float32)
            else:
                T = min(op_v, op_u,ME)
                print(op_v, op_u, op_e, ME)
                feature = np.concatenate(
                    (opu_features[:T], opv_features[:T],milkmeFeature[:T]), axis=1
                ).astype(np.float32)


            self.features.append(feature)

            if self.aug and s_label==0 or self.aug and s_label==1:
                t_length = feature.shape[0]
                for i in range(5):# if s_label==0 else 4
                    f_length = int(random.random()*t_length)
                    if f_length<200:
                        continue
                    t_start = random.randint(1, t_length-f_length)
                    self.labels.append(s_label)
                    self.features.append(feature[t_start:t_start+f_length,:])
                    # print(feature[t_start:t_start+f_length,:].shape)

        # print(f"ALL:{len(self.labels)}, Positive:{np.sum(self.labels)}, Negative:{len(self.labels)-np.sum(self.labels)}")
        split = 'Train' if self.train else 'Val'
        print(f"ALL {split} videos:{len(self.labels)}")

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

class MILK(data.Dataset):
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
        self.sample = []

        csv_df = pd.read_csv(self.root / "milk_annotation_subGood1031.csv",sep=";")
        for idx, sample in csv_df.iterrows():
                if self.is_sample(sample):
                    s_id = sample['subject'] +'_'+ sample['video']
                    # sex_id = sample['subject'] +'_'+ sample['example_video']                    
                    if 'index' in s_id:
                        continue
                    s_label = int(sample['label'])
                    self.labels.append(s_label)
                    self.sample.append(s_id)

                    featuresZip_path = self.root / 'MILK_select_npz_features' / f"{s_id}.npz" 
                    # featuresZip_path = self.root / 'MILK_npz_features' / f"{s_id}.npz" 
                    # featuresZip_path = self.root / 'ME_op_mamba_extractMILK_select' / f"{s_id}.npz" 
                    featuresZip = np.load(featuresZip_path, allow_pickle=True)
                    # arcface_features = featuresZip['arcFace_features']
                    # affecnet8_features=featuresZip["DAN_features"]
                    opu_features=featuresZip["op_u_features"]
                    opv_features=featuresZip["op_v_features"]
                    ope_features=featuresZip["op_e_features"]

                    mamba_milkmeFeature_path = self.root / 'ME_opep90feature_mamba_extractMILK_select' / f"{s_id}.npy"
                    milkmeFeature = np.load(mamba_milkmeFeature_path, allow_pickle=True)

                    op_v, op_u, op_e, ME = opv_features.shape[0], opu_features.shape[0], ope_features.shape[0], milkmeFeature.shape[0]
                    if op_v == op_u and op_u == op_e and op_e == ME:
                        feature = np.concatenate(
                            (opu_features, opv_features,milkmeFeature), axis=1
                        ).astype(np.float32)
                    else:
                        T = min(op_v, op_u,ME)
                        print(op_v, op_u, op_e, ME)
                        feature = np.concatenate(
                            (opu_features[:T], opv_features[:T],milkmeFeature[:T]), axis=1
                        ).astype(np.float32)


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
        split = 'Train' if self.train else 'Val'
        print(f"ALL {split} videos:{len(self.labels)}")

        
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
    
class MILKsample(data.Dataset):
    def __init__(
        self, root: Union[str, Path] , sub: str="", fold: str="", 
        gender: str="both", transform=None, target_transform=None, aug=False, train=True
    ):
        self.root = root if isinstance(root, Path) else Path(root)
        self.fold = fold
        self.sub = sub
        self.gender = gender
        self.transform = transform
        self.target_transform = target_transform
        self.aug = aug
        self.train = train

        self.features = []
        self.labels = []
        self.sample = []

        csv_df = pd.read_csv(self.root / "milk_annotation_subGood513.csv",sep=";")
        for idx, sample in csv_df.iterrows():
                if self.is_sample(sample):
                    s_id = sample['subject'] +'_'+ sample['video']                   
                    if 'index' in s_id:
                        continue
                    s_label = int(sample['label'])
                    self.labels.append(s_label)
                    self.sample.append(s_id)

                    featuresZip_path = self.root / 'MILK_select_npz_features' / f"{s_id}.npz"  
                    featuresZip = np.load(featuresZip_path, allow_pickle=True)
                    opu_features=featuresZip["op_u_features"]
                    opv_features=featuresZip["op_v_features"]
                    ope_features=featuresZip["op_e_features"]

                    mamba_milkmeFeature_path = self.root / 'ME_opep90feature_mamba_extractMILK_select' / f"{s_id}.npy"
                    milkmeFeature = np.load(mamba_milkmeFeature_path, allow_pickle=True)

                    # concat op features along the 2nd axis
                    # T_v, T_a = arcface_features.shape[0], affecnet8_features.shape[0]
                    # op_v, op_u, op_e = opv_features.shape[0], opu_features.shape[0], ope_features.shape[0]
                    # if op_v == op_u and op_u == op_e and T_v == T_a and op_u == T_a:
                    #     feature = np.concatenate(
                    #         (arcface_features, affecnet8_features, opu_features, opv_features, ope_features), axis=1
                    #     ).astype(np.float32)
                    # else:
                    #     T = min(op_v, op_u, op_e, T_v, T_a)
                    #     feature = np.concatenate(
                    #         (arcface_features[:T], affecnet8_features[:T], opu_features[:T], opv_features[:T], ope_features[:T]), axis=1
                    #     ).astype(np.float32)

                    # concat op features along the 2nd axis
                    op_v, op_u, op_e, ME = opv_features.shape[0], opu_features.shape[0], ope_features.shape[0], milkmeFeature.shape[0]
                    if op_v == op_u and op_u == op_e and op_e == ME:
                        feature = np.concatenate(
                            (opu_features, opv_features,milkmeFeature), axis=1
                        ).astype(np.float32)
                    else:
                        T = min(op_v, op_u,ME)
                        feature = np.concatenate(
                            (opu_features[:T], opv_features[:T],milkmeFeature[:T]), axis=1
                        ).astype(np.float32)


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
        fold = sample['video']#subject
        sub = sample['subject']
        if self.train:
            return fold != self.fold and sub != self.sub
        return fold == self.fold and sub == self.sub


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

class MILK_MaE(data.Dataset):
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
        self.sample = []

        csv_df = pd.read_csv(self.root / "milk_annotation_subGood1031.csv",sep=";")
        for idx, sample in csv_df.iterrows():
                if self.is_sample(sample):
                    s_id = sample['subject'] +'_'+ sample['video']
                    # sex_id = sample['subject'] +'_'+ sample['example_video']                    
                    if 'index' in s_id:
                        continue
                    s_label = int(sample['label'])
                    self.labels.append(s_label)
                    self.sample.append(s_id)

                    featuresZip_path = self.root / 'MILK_select_npz_features' / f"{s_id}.npz" 
                    # featuresZip_path = self.root / 'MILK_npz_features' / f"{s_id}.npz" 
                    # featuresZip_path = self.root / 'ME_op_mamba_extractMILK_select' / f"{s_id}.npz" 
                    featuresZip = np.load(featuresZip_path, allow_pickle=True)
                    arcface_features = featuresZip['arcFace_features']
                    affecnet8_features=featuresZip["DAN_features"]
                    opu_features=featuresZip["op_u_features"]
                    opv_features=featuresZip["op_v_features"]
                    # ope_features=featuresZip["op_e_features"]

                    op_v, op_u = opv_features.shape[0], opu_features.shape[0]
                    MaE1, MaE2 = arcface_features.shape[0],affecnet8_features.shape[0]
                    if op_v == op_u and op_u == MaE1 and MaE2 == MaE1:
                        feature = np.concatenate(
                            (opu_features, opv_features,arcface_features), axis=1
                        ).astype(np.float32)
                    else:
                        T = min(op_v, op_u,MaE1)
                        print(op_v, op_u, MaE1)
                        feature = np.concatenate(
                            (opu_features[:T], opv_features[:T],arcface_features[:T]), axis=1
                        ).astype(np.float32)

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
        split = 'Train' if self.train else 'Val'
        print(f"ALL {split} videos:{len(self.labels)}")

        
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

class MILK_oneFeature(data.Dataset):
    def __init__(
        self, root: Union[str, Path], fold: str="", 
        gender: str="both", transform=None, target_transform=None, aug=False, train=True,
        feature_key: str="ME"
    ):
        self.root = root if isinstance(root, Path) else Path(root)
        self.fold = fold
        self.gender = gender
        self.transform = transform
        self.target_transform = target_transform
        self.aug = aug
        self.train = train
        self.feature_key = feature_key.lower()
        if self.feature_key not in {"arcface", "dan", "me"}:
            raise ValueError("feature_key must be one of: 'arcface', 'dan', 'me'")

        self.features = []
        self.labels = []
        self.sample = []

        csv_df = pd.read_csv(self.root / "milk_annotation_subGood1031.csv",sep=";")
        for idx, sample in csv_df.iterrows():
                if self.is_sample(sample):
                    s_id = sample['subject'] +'_'+ sample['video']
                    # sex_id = sample['subject'] +'_'+ sample['example_video']                    
                    if 'index' in s_id:
                        continue
                    s_label = int(sample['label'])
                    self.labels.append(s_label)
                    self.sample.append(s_id)

                    featuresZip_path = self.root / 'MILK_select_npz_features' / f"{s_id}.npz" 
                    featuresZip = np.load(featuresZip_path, allow_pickle=True)
                    arcface_features = featuresZip['arcFace_features']
                    affecnet8_features=featuresZip["DAN_features"]
                    
                    mamba_milkmeFeature_path = self.root / 'ME_opep90feature_mamba_extractMILK_select' / f"{s_id}.npy"
                    milkmeFeature = np.load(mamba_milkmeFeature_path, allow_pickle=True)

                    MaE1, MaE2, ME = arcface_features.shape[0], affecnet8_features.shape[0],milkmeFeature.shape[0]
                    if self.feature_key == "arcface":
                        feature = arcface_features.astype(np.float32)
                    elif self.feature_key == "dan":
                        feature = affecnet8_features.astype(np.float32)
                    else:
                        # Keep historical ME source consistent with existing class behavior.
                        feature = milkmeFeature.astype(np.float32)

                    if ME != MaE1 or ME != MaE2:
                        print(ME, MaE1, MaE2)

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
        split = 'Train' if self.train else 'Val'
        print(f"ALL {split} videos:{len(self.labels)}")

        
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


def get_MILKmeCAT_dataloader(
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
    dataset = MILK(root, fold, gender, transform, target_transform, aug, train)
    dataloader = data.DataLoader(
        dataset, batch_size=batch_size, 
        collate_fn=_collate_fn,
        shuffle=train,
    )
    return dataloader

def get_MILKmeCAT_Lsample_dataloader(
    root: Union[str, Path], sub: str="", fold: str="", batch_size: int=8, 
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
    dataset = MILKsample(root, sub, fold, gender, transform, target_transform, aug, train)
    dataloader = data.DataLoader(
        dataset, batch_size=batch_size, 
        collate_fn=_collate_fn,
        shuffle=train,
    )
    return dataloader

def get_MILKmeCAT_nSpl_dataloader(
    root: Union[str, Path], split: str="", batch_size: int=8, 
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
    dataset = MILK_nSpl(root, split, gender, transform, target_transform, aug, train)
    dataloader = data.DataLoader(
        dataset, batch_size=batch_size, 
        collate_fn=_collate_fn,
        shuffle=train
    )
    return dataloader

def get_MILKmaeCAT_dataloader(
    root: Union[str, Path], fold: str="", batch_size: int=8, 
    gender: str="both", train: bool=True,
    transform=None, target_transform=None, aug=True
):

    dataset = MILK_MaE(root, fold, gender, transform, target_transform, aug, train)
    dataloader = data.DataLoader(
        dataset, batch_size=batch_size, 
        collate_fn=_collate_fn,
        shuffle=train,
    )
    return dataloader

def get_MILKoneF_dataloader(
    root: Union[str, Path], fold: str="", batch_size: int=8, 
    gender: str="both", train: bool=True,
    transform=None, target_transform=None, aug=True, feature_key: str="ME"
):

    dataset = MILK_oneFeature(
        root, fold, gender, transform, target_transform, aug, train, feature_key
    )
    dataloader = data.DataLoader(
        dataset, batch_size=batch_size, 
        collate_fn=_collate_fn,
        shuffle=train,
    )
    return dataloader

if __name__ == '__main__':
    train_loader = get_MILKmeCAT_dataloader(
        "D:/FacialExpression/TCN-Trans_final/features/EXPR_Full_rawCrop_OFsamples", 
        'sub01', 2, 0, train=True
        )
    print(f"train_loader: {len(train_loader.dataset)} samples")
    valid_loader = get_MILKmeCAT_dataloader(
        "D:/FacialExpression/TCN-Trans_final/features/EXPR_Full_rawCrop_OFsamples", 
        'sub01', 2, 0, train=False
    )  
    print(f"valid_loader: {len(valid_loader.dataset)} samples")

    b1 = next(iter(train_loader))[0]
    print(f"A train_loader batch: shape={b1.shape}, dtype={b1.dtype}")
    b2 = next(iter(valid_loader))[0]
    print(f"A valid_loader batch: shape={b2.shape}, dtype={b2.dtype}")
