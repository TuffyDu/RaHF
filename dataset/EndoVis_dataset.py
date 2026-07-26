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






        self.ann = []
        self._load_annotations(QA_root)
        self.train = is_train


        path_parts = QA_root.split('/')
        qa_index = path_parts.index('QA')
        path_parts[qa_index] = 'images'
        self.img_root = '/'.join(path_parts)

        self.transform = transform

















        try:
            self.h5f = h5py.File(img_hdf, 'r')
            self.features_dataset = self.h5f["features"]


        except Exception as e:
            raise RuntimeError(f"Error opening HDF5 file: {e}")

        self.labels = [
            "kidney",
            "Idle",
            "Grasping",
            "Retraction",
            "Tissue_Manipulation",
            "Tool_Manipulation",
            "Cutting",
            "Cauterization",
            "Suction",
            "Looping",
            "Suturing",
            "Staple",
            "Ultrasound_Sensing",
            "Clipping",
            "left-top",
            "right-top",
            "left-bottom",
            "right-bottom",
            "bipolar_forceps",
            "monopolar_curved_scissors",
            "prograsp_forceps",
            "ultrasound_probe",
            "stapler",
            "large_needle_driver",
            "clip_applier",
            "suction"

        ]






























































    def _load_annotations(self, QA_root):
        if not os.path.isdir(QA_root):
            raise ValueError(f"QA_root '{QA_root}' 不是一个有效的目录。")


        txt_files = glob.glob(os.path.join(QA_root, "**", "*.txt"), recursive=True)

        for file in txt_files:
            try:
                with open(file, "r", encoding="utf-8") as f:
                    lines = [line.strip("\n") for line in f if line.strip()]
                for idx, line in enumerate(lines):
                    self.ann.append([file, line])
            except (json.JSONDecodeError, IOError) as e:
                print(f"加载文件 {file} 出错: {e}")

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, idx):
        ann = self.ann[idx]

        base_name = os.path.basename(ann[0]).replace(".txt", "")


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


        if isinstance(global_feat, (np.ndarray, list)) is False:
            global_feat = np.array(global_feat, dtype=np.float32)
        global_feat = torch.tensor(global_feat, dtype=torch.float32)

        if isinstance(local_feat, (np.ndarray, list)) is False:
            local_feat = np.array(local_feat, dtype=np.float32)
        local_feat = torch.tensor(local_feat, dtype=torch.float32)


        if not isinstance(local_box, (np.ndarray, list)):
            local_box = np.array(local_box, dtype=np.float32)
        local_box = torch.tensor(local_box, dtype=torch.float32)


        detect_label = self.features_dataset[base_name]['label'][()]
        detect_label = torch.tensor(detect_label, dtype=torch.long)


        question = self.ann[idx][1].split("|")[0]
        label = self.labels.index(str(self.ann[idx][1].split("|")[1]))

        return global_feat, local_feat, image, question, label, local_box, detect_label, base_name






