import os
import re
import json
from PIL import Image
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset
import pickle
import torch
import glob
import pdb
import h5py

from dataset.randaugment import RandomAugment

class EndoVis_dataset(Dataset):
    def __init__(self, QA_root, img_hdf, transform, is_train=True):

        # 
        # 参数:
        #     QA_root (str): 包含多个标注 txt 文件的目录路径。
        #     img_hdf: 存储图像名称（如VID06_000519）、全局特征（1*768）、局部特征（15*768）
        # 
        self.ann = []  # 存储所有标注数据
        self._load_annotations(QA_root)
        self.train = is_train

         # 将 QA_root 拆分为路径部分，并替换 'QA' 为 'images'
        path_parts = QA_root.split('/')
        qa_index = path_parts.index('QA')
        path_parts[qa_index] = 'images'
        self.img_root = '/'.join(path_parts)

        self.transform = transform

        # normalize = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        # self.train_transform = transforms.Compose([
        #     transforms.RandomResizedCrop(224, scale=(0.5, 1.0), interpolation=Image.BICUBIC),
        #     transforms.RandomHorizontalFlip(),
        #     RandomAugment(2, 7, isPIL=True, augs=['Identity', 'AutoContrast', 'Equalize', 'Brightness', 'Sharpness',
        #                                         'ShearX', 'ShearY', 'TranslateX', 'TranslateY', 'Rotate']),
        #     transforms.ToTensor(),
        #     normalize,
        # ])
        # self.test_transform = transforms.Compose([
        #     transforms.Resize((224, 224), interpolation=Image.BICUBIC),
        #     transforms.ToTensor(),
        #     normalize,
        # ])

        # 打开 HDF5 文件
        try:
            self.h5f = h5py.File(img_hdf, 'r')
            self.features_dataset = self.h5f["features"]
            # sample_count = len(self.features_dataset)
            # print(f"Total samples stored: {sample_count}")
        except Exception as e:
            raise RuntimeError(f"Error opening HDF5 file: {e}")
        
        self.labels = [
            "kidney",                    #0
            "Idle",                      #1     空闲
            "Grasping",                  #2     抓取
            "Retraction",                #3     回缩
            "Tissue_Manipulation",       #4     组织操作
            "Tool_Manipulation",         #5     工具操作
            "Cutting",                   #6     切割
            "Cauterization",             #7     烧灼
            "Suction",                   #8     抽吸
            "Looping",                   #9     打圈
            "Suturing",                  #10    缝合
            "Staple",                    #11    钉合
            "Ultrasound_Sensing",        #12    超声波感应
            "Clipping",                  #13    剪切
            "left-top",                  #14
            "right-top",                 #15
            "left-bottom",               #16
            "right-bottom",              #17
            "bipolar_forceps",           #18    双极电凝钳
            "monopolar_curved_scissors", #19    单极弯剪刀
            "prograsp_forceps",          #20    Prograsp（抓握型）钳
            "ultrasound_probe",          #21    超声探头
            "stapler",                   #22    自动缝合器
            "large_needle_driver",       #23    大号持针器
            "clip_applier",              #24    血管夹施器
            "suction"                    #25    吸引器

        ]

        "..........................................."
        # # 设置需要处理的 idx 列表
        # # idx_list = [9, 10, 11, 12, 13, 14]
        # idx_list = [0, 1, 2, 3, 4, 5]
        # # pdb.set_trace()
        # # 遍历 idx 列表
        # for idx in idx_list:
        #     ann = self.ann[idx]
            
        #     # 提取文件名
        #     base_name = os.path.basename(ann[0]).replace(".txt", "")

        #     # 拼接图像路径并加上 .png 后缀
        #     if self.train:
        #         image_path = os.path.join(self.img_root, f"{base_name}.png")
        #     else:
        #         image_path = os.path.join(self.img_root, f"{base_name}.jpg")
        #     image = Image.open(image_path).convert('RGB')
        #     image_train = self.transform(image)
            
        #     # 提取全局特征和局部特征
        #     global_feat = self.features_dataset[base_name]['global_feature']
        #     local_feat = self.features_dataset[base_name]['local_feature']
        #     detect_label = self.features_dataset[base_name]['label']
        #     local_box = self.features_dataset[base_name]['local_box']
            
        #     # 确保 global_feat 和 local_feat 是 numpy 数组，然后再转换为 PyTorch 张量
        #     if isinstance(global_feat, (np.ndarray, list)) is False:
        #         global_feat = np.array(global_feat, dtype=np.float32)  # 将 global_feat 转换为 numpy 数组
        #     global_feat = torch.tensor(global_feat, dtype=torch.float32)  # 将 numpy 数组转换为 PyTorch 张量

        #     if isinstance(local_feat, (np.ndarray, list)) is False:
        #         local_feat = np.array(local_feat, dtype=np.float32)  # 将 local_feat 转换为 numpy 数组
        #     local_feat = torch.tensor(local_feat, dtype=torch.float32)  # 将 numpy 数组转换为 PyTorch 张量

        #     # 1. local_box 转换为 Tensor
        #     if not isinstance(local_box, (np.ndarray, list)):
        #         local_box = np.array(local_box, dtype=np.float32)
        #     local_box = torch.tensor(local_box, dtype=torch.float32)

        #     # 假设 detect_label 是从 HDF5 文件中读取的 Dataset 对象
        #     detect_label = self.features_dataset[base_name]['label'][()]  
        #     detect_label = torch.tensor(detect_label, dtype=torch.long)

        #     # 提取问题和答案
        #     question = self.ann[idx][1].split("|")[0]
        #     label = self.labels.index(str(self.ann[idx][1].split("|")[1]))
        #     # pdb.set_trace()

        #     # 输出或处理特征和问题
        #     print(f"Index: {idx}")
        #     print(f"ann: {ann}")
        #     print(f"Question: {question}")
        #     # print(f"Global Feature: {global_feat}")
        #     # print(f"Local Feature: {local_feat}")
        #     print(f"Label: {label}")
        #     print(f"Detect label: {detect_label}")
        #     print(f"Local box: {local_box}")
        #     print("---------------------------------------------------------")
        #     pdb.set_trace()
        # # pdb.set_trace()

    def _load_annotations(self, QA_root):
        "从 QA_root 目录下的所有 txt 文件加载标注数据。"
        if not os.path.isdir(QA_root):
            raise ValueError(f"QA_root '{QA_root}' 不是一个有效的目录。")

        # 使用 glob 筛选出所有 .txt 文件
        txt_files = glob.glob(os.path.join(QA_root, "**", "*.txt"), recursive=True)

        for file in txt_files:
            try:
                with open(file, "r", encoding="utf-8") as f:
                    lines = [line.strip("\n") for line in f if line.strip()]  # 读取所有非空行
                for idx, line in enumerate(lines):
                    self.ann.append([file, line])
            except (json.JSONDecodeError, IOError) as e:
                print(f"加载文件 {file} 出错: {e}")
    
    def __len__(self):
        return len(self.ann)

    def __getitem__(self, idx):
        ann = self.ann[idx]
        # 提取文件名
        base_name = os.path.basename(ann[0]).replace(".txt", "")

        # 拼接图像路径并加上 .png 后缀
        if self.train:
            image_path = os.path.join(self.img_root, f"{base_name}.png")
        else:
            image_path = os.path.join(self.img_root, f"{base_name}.jpg")
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image)


        global_feat = self.features_dataset[base_name]['global_feature']
        local_feat = self.features_dataset[base_name]['local_feature']
        detect_label = self.features_dataset[base_name]['label']
        local_box = self.features_dataset[base_name]['local_box']

        # 确保 global_feat 和 local_feat 是 numpy 数组，然后再转换为 PyTorch 张量
        if isinstance(global_feat, (np.ndarray, list)) is False:
            global_feat = np.array(global_feat, dtype=np.float32)  # 将 global_feat 转换为 numpy 数组
        global_feat = torch.tensor(global_feat, dtype=torch.float32)  # 将 numpy 数组转换为 PyTorch 张量

        if isinstance(local_feat, (np.ndarray, list)) is False:
            local_feat = np.array(local_feat, dtype=np.float32)  # 将 local_feat 转换为 numpy 数组
        local_feat = torch.tensor(local_feat, dtype=torch.float32)  # 将 numpy 数组转换为 PyTorch 张量

        # 1. local_box 转换为 Tensor
        if not isinstance(local_box, (np.ndarray, list)):
            local_box = np.array(local_box, dtype=np.float32)
        local_box = torch.tensor(local_box, dtype=torch.float32)

        # 假设 detect_label 是从 HDF5 文件中读取的 Dataset 对象
        detect_label = self.features_dataset[base_name]['label'][()]  
        detect_label = torch.tensor(detect_label, dtype=torch.long)

         # question and answer
        question = self.ann[idx][1].split("|")[0]
        label = self.labels.index(str(self.ann[idx][1].split("|")[1]))

        return global_feat, local_feat, image, question, label, local_box, detect_label, base_name






