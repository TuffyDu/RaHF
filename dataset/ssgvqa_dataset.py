import os
import re
import json
from PIL import Image
from torch.utils.data import Dataset
import pickle
import torch
import glob
import pdb


class SSGVQA_dataset(Dataset):
    def __init__(self, QA_root, transform, img_root, box_root, is_train=False):

        self.ann = []
        self._load_annotations(QA_root)

        self.transform = transform
        self.img_root = img_root
        self.box_root = box_root
        if is_train:
            self.root = "train"
        else:
            self.root = "test"


        self.labels = [
            "0",
            "1",
            "10",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "False",
            "True",
            "abdominal_wall_cavity",
            "adhesion",
            "anatomy",
            "aspirate",
            "bipolar",
            "blood_vessel",
            "blue",
            "brown",
            "clip",
            "clipper",
            "coagulate",
            "cut",
            "cystic_artery",
            "cystic_duct",
            "cystic_pedicle",
            "cystic_plate",
            "dissect",
            "fluid",
            "gallbladder",
            "grasp",
            "grasper",
            "gut",
            "hook",
            "instrument",
            "irrigate",
            "irrigator",
            "liver",
            "omentum",
            "pack",
            "peritoneum",
            "red",
            "retract",
            "scissors",
            "silver",
            "specimen_bag",
            "specimenbag",
            "white",
            "yellow",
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
                    if idx >= 2:
                        self.ann.append([file, line])
            except (json.JSONDecodeError, IOError) as e:
                print(f"加载文件 {file} 出错: {e}")

    def _load_boxes(self, box_path):
        labels = []
        boxes = []
        confidences = []

        with open(box_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 6:
                    label = int(parts[0])
                    x, y, w, h = map(float, parts[1:5])
                    confidence = float(parts[5])


                    labels.append(label)
                    boxes.append((x, y, w, h))
                    confidences.append(confidence)


        while len(boxes) < 20:
            boxes.append((0.0, 0.0, 0.0, 0.0))
            labels.append(0)
            confidences.append(0.0)


        boxes = torch.tensor(boxes, dtype=torch.float32)

        return labels, boxes, confidences

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, idx):
        ann = self.ann[idx]

        base_name = os.path.basename(ann[0]).replace(".txt", "")


        img_path = os.path.join(self.img_root, self.root, base_name + ".png")


        image = Image.open(img_path).convert("RGB")

        image = self.transform(image)


        box_path = os.path.join(self.box_root, self.root, base_name + ".txt")



        labels, box, confidences = self._load_boxes(box_path)


        question = self.ann[idx][1].split("|")[0]
        label = self.labels.index(str(self.ann[idx][1].split("|")[1]))




        return image, question, label, box


