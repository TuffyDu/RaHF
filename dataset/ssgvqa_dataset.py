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

        """
        参数:
            QA_root (str): 包含多个标注 txt 文件的目录路径。
            transform (callable, optional): 应用于数据的转换函数。
            img_root (str, optional): 包含图像的目录路径。
            box_root (str, optional): 包含边界框数据的目录路径。
        """
        self.ann = []  # 存储所有标注数据
        self._load_annotations(QA_root)

        self.transform = transform  # 数据转换
        self.img_root = img_root  # 图像数据路径
        self.box_root = box_root  # 边界框数据路径
        if is_train:
            self.root = "train"
        else:
            self.root = "test"

        # labels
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

        # pdb.set_trace()
        # "..........................................."
        # idx = 9
        # ann = self.ann[idx]
        # # 提取文件名
        # base_name = os.path.basename(ann[0]).replace(".txt", "")

        # # 构建图像路径和
        # img_path = os.path.join(self.img_root, "train", base_name + ".png")
        # # 读取图像
        # image = Image.open(img_path).convert("RGB")
        # # 应用转换函数
        # image = self.transform(image)

        # # 边界框路径
        # box_path = os.path.join(self.box_root, "train", base_name + ".txt")
        # # with open(box_path, "r", encoding="utf-8") as f:
        # #     print(f)
        # labels, box, confidences = self._load_boxes(box_path)

        #  # question and answer
        # question = self.ann[idx][1].split("|")[0]
        # label = self.labels.index(str(self.ann[idx][1].split("|")[1]))
        # pdb.set_trace()

    def _load_annotations(self, QA_root):
        """从 QA_root 目录下的所有 txt 文件加载标注数据。"""
        if not os.path.isdir(QA_root):
            raise ValueError(f"QA_root '{QA_root}' 不是一个有效的目录。")

        # 使用 glob 筛选出所有 .txt 文件
        txt_files = glob.glob(os.path.join(QA_root, "**", "*.txt"), recursive=True)

        for file in txt_files:
            try:
                with open(file, "r", encoding="utf-8") as f:
                    lines = [line.strip("\n") for line in f if line.strip()]  # 读取所有非空行
                for idx, line in enumerate(lines):
                    if idx >= 2:  # 从第 3 行开始处理数据
                        self.ann.append([file, line])
            except (json.JSONDecodeError, IOError) as e:
                print(f"加载文件 {file} 出错: {e}")

    def _load_boxes(self, box_path):
        """
        从 YOLOv5 格式的 txt 文件中读取标签、边界框和置信度信息，并补充不足15个框的部分。

        参数:
            box_path (str): 边界框 txt 文件路径。

        返回:
            labels (list): 每个边界框的标签。
            boxes (list): 每个边界框的坐标 (x, y, w, h)。
            confidences (list): 每个边界框的置信度。
        """
        labels = []
        boxes = []
        confidences = []

        with open(box_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 6:  # 格式: label x y w h confidence
                    label = int(parts[0])  # 标签
                    x, y, w, h = map(float, parts[1:5])  # 归一化坐标
                    confidence = float(parts[5])  # 置信度

                    # 分别存储标签和坐标
                    labels.append(label)
                    boxes.append((x, y, w, h))
                    confidences.append(confidence)

        # 如果边界框数量不足15个，使用(0, 0, 0, 0)补充
        while len(boxes) < 15:
            boxes.append((0.0, 0.0, 0.0, 0.0))
            labels.append(0)  # 默认标签为0
            confidences.append(0.0)  # 默认置信度为0

        # 将boxes转换为张量矩阵，形状为(15, 4)
        boxes = torch.tensor(boxes, dtype=torch.float32)

        return labels, boxes, confidences

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, idx):
        ann = self.ann[idx]
        # 提取文件名
        base_name = os.path.basename(ann[0]).replace(".txt", "")

        # 构建图像路径和
        img_path = os.path.join(self.img_root, self.root, base_name + ".png")
        # img_path = os.path.join(self.img_root, "test", base_name + ".png")
        # 读取图像
        image = Image.open(img_path).convert("RGB")
        # 应用转换函数
        image = self.transform(image)

        # 边界框路径
        box_path = os.path.join(self.box_root, self.root, base_name + ".txt")
        # box_path = os.path.join(self.box_root, "test", base_name + ".txt")
        # with open(box_path, "r", encoding="utf-8") as f:
        #     print(f)
        labels, box, confidences = self._load_boxes(box_path)

        # question and answer
        question = self.ann[idx][1].split("|")[0]
        label = self.labels.index(str(self.ann[idx][1].split("|")[1]))
        # print('question: ', question)
        # print('label: ', label)
        # print('box: ', box_path)

        return image, question, label, box


