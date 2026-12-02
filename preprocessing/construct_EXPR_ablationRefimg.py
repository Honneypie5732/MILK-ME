# %%
import glob
import os
import csv
import natsort
import numpy as np
from tqdm import tqdm
import cv2
from scipy.interpolate import interp2d
import torch.nn.functional as F
import pandas as pd

def construct_ref_img(ref_dir, faceFeature_dir, ref_sample_root):
    affecnet8_dir = os.path.join(faceFeature_dir, "DAN_features")#DAN-affecnet8
    arcface_dir = os.path.join(faceFeature_dir, "arcFace_features")#arcFace特征文件路径
    opu_dir = os.path.join(ref_dir, "op_u_features")#op_u
    opv_dir = os.path.join(ref_dir, "op_v_features")#op_v特征文件路径
    ope_dir = os.path.join(ref_dir, "op_e_features")#op_e特征文件路径

    csv_df = pd.read_csv(label_file_path,sep=";")
    # csv_df = csv_df[csv_df['data']!='sammCropped']
    csv_df = csv_df[csv_df['data']=='sammCropped']
    for idx, row in csv_df.iterrows():
        labels = []
        sub = row['subject']
        data_features = 'rawCrop_' + row['data'][:-7].upper()+'_features'
        file_prefix = '{}_{}'.format(row['subject'], row['clip'])
        # file_prefix = '{}_{}'.format('s20', 's20_ne_03')

        #arcFace
        file_list = glob.glob(os.path.join(arcface_dir, data_features, f'*{file_prefix}*'))#具有相同前缀的文件
        file_list = natsort.natsorted(file_list)
        
        onset_idx = file_list.index(os.path.join(arcface_dir, data_features, file_prefix + '_'+ row['onset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        offset_idx = file_list.index(os.path.join(arcface_dir, data_features, file_prefix + '_'+ row['offset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        file_list = file_list[onset_idx:offset_idx+1]
        print(file_prefix,len(file_list))
        
        img_arcface_features = []
        for feature_file in tqdm(file_list, desc='Processing'):
            img_arcface_feature = np.load(feature_file)[0]
            img_arcface_features.append(img_arcface_feature)
        img_arcface_features = np.stack(img_arcface_features)  # 从begin到end的所有帧的特征
        print('img_arcface_features  {}_{}    {}'.format(row['subject'], row['clip'], img_arcface_features.shape))

        #DAN-Affecnet8
        file_list = glob.glob(os.path.join(affecnet8_dir, data_features, f'*{file_prefix}*'))#具有相同前缀的文件
        file_list = natsort.natsorted(file_list)

        onset_idx = file_list.index(os.path.join(affecnet8_dir, data_features, file_prefix + '_'+ row['onset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        offset_idx = file_list.index(os.path.join(affecnet8_dir, data_features, file_prefix + '_'+ row['offset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        file_list = file_list[onset_idx:offset_idx+1]
        print(file_prefix,len(file_list))
        
        img_affecnet8_features = []
        for feature_file in tqdm(file_list, desc='Processing'):
            img_affecnet8_feature = np.load(feature_file)
            img_affecnet8_features.append(img_affecnet8_feature)
        img_affecnet8_features = np.stack(img_affecnet8_features)  # 从begin到end的所有帧的特征
        print('img_affecnet8_features  {}_{}    {}'.format(
            row['subject'], row['clip'], img_affecnet8_features.shape
            ))

        #opu
        file_list = glob.glob(os.path.join(opu_dir, data_features, f'*{file_prefix}*'))#具有相同前缀的文件
        file_list = natsort.natsorted(file_list)
        
        onset_idx = file_list.index(os.path.join(opu_dir, data_features, file_prefix + '_'+ row['onset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        offset_idx = file_list.index(os.path.join(opu_dir, data_features, file_prefix + '_'+ row['offset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        file_list = file_list[onset_idx:offset_idx+1]
        print(file_prefix,len(file_list))
        
        img_opu_features = []
        for feature_file in tqdm(file_list, desc='Processing'):
            img_opu_feature = np.load(feature_file)
            img_opu_features.append(img_opu_feature)
        img_opu_features = np.stack(img_opu_features)  # 从begin到end的所有帧的特征
        print('img_opu_features  {}_{}    {}'.format(row['subject'], row['clip'], img_opu_features.shape))

        #opv
        file_list = glob.glob(os.path.join(opv_dir, data_features, f'*{file_prefix}*'))#具有相同前缀的文件
        file_list = natsort.natsorted(file_list)
        
        onset_idx = file_list.index(os.path.join(opv_dir, data_features, file_prefix + '_'+ row['onset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        offset_idx = file_list.index(os.path.join(opv_dir, data_features, file_prefix + '_'+ row['offset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        file_list = file_list[onset_idx:offset_idx+1]
        print(file_prefix,len(file_list))
        img_opv_features = []
        for feature_file in tqdm(file_list, desc='Processing'):
            img_opv_feature = np.load(feature_file)
            img_opv_features.append(img_opv_feature)
        img_opv_features = np.stack(img_opv_features)  # 从begin到end的所有帧的特征
        print('img_opv_features  {}_{}    {}'.format(row['subject'], row['clip'], img_opv_features.shape))

        #ope
        file_list = glob.glob(os.path.join(ope_dir, data_features, f'*{file_prefix}*'))#具有相同前缀的文件
        file_list = natsort.natsorted(file_list)
        
        onset_idx = file_list.index(os.path.join(ope_dir, data_features, file_prefix + '_'+ row['onset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        offset_idx = file_list.index(os.path.join(ope_dir, data_features, file_prefix + '_'+ row['offset_frame_path'].split('/')[-1].split('.')[0]+'.npy'))
        file_list = file_list[onset_idx:offset_idx+1]
        print(file_prefix,len(file_list))
        img_ope_features = []
        for feature_file in tqdm(file_list, desc='Processing'):
            img_ope_feature = np.load(feature_file)
            img_ope_features.append(img_ope_feature)
        img_ope_features = np.stack(img_ope_features)  # 从begin到end的所有帧的特征
        print('img_ope_features  {}_{}    {}'.format(row['subject'], row['clip'], img_ope_features.shape))

        labels.append(row['label'])
        select_labels = np.array(labels)
        assert len(img_affecnet8_features) == len(img_arcface_features == len(labels)),[labels,len(img_arcface_features),len(img_affecnet8_features)]
        assert len(img_affecnet8_features) == len(img_opu_features),[len(img_arcface_features),len(img_opu_features)]
        assert len(img_opu_features) == len(img_opv_features == len(img_ope_features)),[len(img_opu_features),len(img_opv_features),len(img_ope_features)]

        sample_dir = ref_sample_root + '/' + row['data'][:-7].upper()+'_EXPR_opfeatures'
        #'_EXPR_opfeatures'包含arface、dan、opu、opv、ope
        if not os.path.exists(sample_dir):
            os.makedirs(sample_dir)
        save_path = os.path.join(sample_dir, file_prefix+".npz")
        
        np.savez(save_path,
                select_arcface_features=img_arcface_features, 
                select_affecnet8_features=img_affecnet8_features,
                select_opu_features=img_opu_features,
                select_opv_features=img_opv_features,
                select_ope_features=img_ope_features,
                select_labels = select_labels)
        print(save_path)

sample_root = "D:/FacialExpression/TCN-Trans_final/features/EXPR_Full_rawCrop_ablationRefimg"
label_file_path = "D:/FacialExpression/TCN-Trans_final/features/data_apex.csv"
features_dir = "D:/Dataset/2-PracticeData/CAS-SAMM-SMIC-OF-Ablation"
faceFeature_dir = "D:/FacialExpression/TCN-Trans_final/features"
refDir = os.listdir(features_dir)

for ref in ['refIdxapex']:
    ref_features_dir = os.path.join(features_dir, ref)
    ref_sample_root = os.path.join(sample_root,ref)
    construct_ref_img(ref_features_dir, faceFeature_dir, ref_sample_root)

