# %%
import glob
import os
import numpy as np
from tqdm import tqdm

# %%
# def split_sample(length,window=15,stride=10):
#     splits = []
#     for i in range(length//stride):
#         # begin = stride * i + 1
#         begin = stride * i
#         end = begin + window
#         if end > length:
#             begin = length - window
#             end = length
#             if i > ((length-window)//stride+1):
#                 break
#         if length < window:
#             raise ValueError("length should be greater than or equal to window")        
#         splits.append([begin,end])
#         if end == length:
#             return splits
#     return splits

def split_sample(length,window=15,stride=10):
    splits = []
    for i in range((length-window)//stride+2):
        begin = stride * i
        end = begin + window
        if end > length:
            begin = length - window
            end = length
        if length < window:
            raise ValueError("length should be greater than or equal to window")        
        splits.append([begin,end])
        if end == length:
            return splits
    return splits

# %%
window = 15
stride = 10
L = 0
dest_dir = f"TCN-trans/features/EXPR_fullSplits_w{window}_s{stride}/all_rawCrop_newsplit_shortOF_all_samples"#目标文件夹
src_dir = "/data/zqy/TCN-trans/features/EXPR_Full_rawCrop_shortOFsamples"

if not os.path.exists(dest_dir):
    print(dest_dir)
    os.makedirs(dest_dir)

mods  = glob.glob(os.path.join(src_dir, "**/*.npz"))
for mod in mods:
    # mod = 'sub16_EP01_08.npz'
    save_dir = os.path.join(dest_dir,mod.split("/")[-1].split(".")[0])
    os.makedirs(save_dir,exist_ok=True)
    data = np.load(mod)
    select_arcface_features=data["select_arcface_features"]
    select_affecnet8_features=data["select_affecnet8_features"]
    select_opu_features=data["select_opu_features"]
    select_opv_features=data["select_opv_features"]
    select_ope_features=data["select_ope_features"]

    select_labels=data["select_labels"]
    length = len(select_opu_features)
    splits = split_sample(length,window,stride)
    L += len(splits)
    for idx,s in enumerate(splits):
        b = s[0]
        e = s[1]
        arcface_features = select_arcface_features[b:e]
        affecnet8_features = select_affecnet8_features[b:e]
        opu_features = select_opu_features[b:e]
        opv_features = select_opv_features[b:e]
        ope_features = select_ope_features[b:e]


        save_path = os.path.join(save_dir,str(idx).zfill(4)+"_"+mod.split("/")[-1].split(".")[0])
        np.savez(save_path, arcface_features=arcface_features,\
            affecnet8_features=affecnet8_features,\
            opu_features=opu_features,\
            opv_features=opv_features,\
            ope_features=ope_features,\
            labels=select_labels)
        print(save_path)
print(L)


