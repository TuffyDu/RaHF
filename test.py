"""
Project: RaHF
-----
Anonymous code release for peer review.
定位模型: Yolov5s
num of boxes: 15
特征提取模型: ConvNeXt-T (ImageNet-22K trained models)  convnext_tiny

correlate model: du_ssgvqa6.py
module: CLIP对比筛选ROI, 语言引导融合(可删), 门控机制融合
训练模式: 冻结图像全局和局部特征提取部分
"""
import os
import argparse

import numpy as np
import pandas as pd
from torch import optim
import torch.utils.data
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import glob
import pdb
import warnings
import wandb
import yaml
from tqdm import tqdm
import time
from datetime import datetime, timedelta
import transformers as tfs
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import csv
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import label_binarize

from models.du_ssgvqa import Du_SSGVQA
# "baseline"
# from models.du_ablation1 import Du_SSGVQA
import du_utils
from dataset import create_dataset, create_loader, SSGvqa_collate_fn

warnings.simplefilter(action="ignore", category=FutureWarning)
"TOKENIZERS_PARALLELISM 是一个用于 Hugging Face tokenizer 的环境变量。"
"当其值设置为 true 时，tokenizer 将在多个线程上并行运行，从而加速文本预处理过程。"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
# Optionally enable W&B when WANDB_API_KEY is set.
if os.getenv("WANDB_API_KEY"):
    os.environ["WANDB_API_KEY"] = os.getenv("WANDB_API_KEY")


def validate(args, val_loader, model):
    model.eval()

    label_true = None
    label_pred = None
    label_score = None

    val_iter = tqdm(enumerate(val_loader),
                    desc=f'Eval',
                    total=len(val_loader)
                    )

    with torch.no_grad():
        for i, (global_feat, local_feat, image, question, label, local_box, detect_label, base_name) in val_iter:

            image = image.to(args.device, non_blocking=True)
            global_feat = global_feat.to(args.device, non_blocking=True)
            local_feat = local_feat.to(args.device, non_blocking=True)
            label = label.to(args.device)
            local_box = local_box.to(args.device)
            detect_label = detect_label.to(args.device)
            # print(base_name)
            # pdb.set_trace()
            outputs = model(global_feat, local_feat, image, question, label, local_box, detect_label, is_train=False)

            scores, predicted = torch.max(F.softmax(outputs, dim=1).data, 1)
            label_true = (
                label.data.cpu()
                if label_true == None
                else torch.cat((label_true, label.data.cpu()), 0)
            )
            label_pred = (
                predicted.data.cpu()
                if label_pred == None
                else torch.cat((label_pred, predicted.data.cpu()), 0)
            )
            label_score = (
                scores.data.cpu()
                if label_score == None
                else torch.cat((label_score, scores.data.cpu()), 0)
            )

    # 确保所有标签和预测已经聚合完成
    label_true = label_true.numpy()
    label_pred = label_pred.numpy()
    label_score = label_score.numpy()  # 将得分转换为numpy数组
    
    "统计Data Type细节"
    # 定义四类的索引范围
    class_indices = {
        'organ': [0],
        'surgical_actions': list(range(1, 14)),     # 1-13
        'spatial_locations': list(range(14, 18)),   # 14-17
        'tools': list(range(18, 26))                # 18-25
    }

    # 保存结果
    results = {}

    # 依次处理每个类别
    for class_name, indices in class_indices.items():
        # 获取属于该类的样本索引
        mask = np.isin(label_true, indices)
        
        # 提取该类的真实标签和预测标签
        true_filtered = label_true[mask]
        pred_filtered = label_pred[mask]
        
        # 计算accuracy和f1-score（使用macro避免标签不平衡影响）
        acc = accuracy_score(true_filtered, pred_filtered)
        _, _, f1, _ = precision_recall_fscore_support(true_filtered, pred_filtered, average='macro', zero_division = 0)
        
        # 统计样本数量
        count = len(true_filtered)

        # 保存结果
        results[class_name] = {
            'accuracy': acc,
            'f1_score': f1,
            'sample_count': count
        }

    # 打印结果
    for k, v in results.items():
        print(f"Class: {k}")
        print(f"  Sample Count: {v['sample_count']}")
        print(f"  Accuracy: {v['accuracy']:.4f}")
        print(f"  F1-score: {v['f1_score']:.4f}\n")

    """评价指标 macro: Accuracy, Precision, Recall, F-score"""
    # pdb.set_trace()
    # 计算准确率 (Accuracy)
    accuracy = accuracy_score(label_true, label_pred)
    # pdb.set_trace()

    precision, recall, f1, _ = precision_recall_fscore_support(label_true, label_pred, average='macro', zero_division = 0)

    # print("Acc: %.6f Precision: %.6f | Recall: %.6f | Fscore: %.6f" % (accuracy, precision, recall, f1))
    # print("Acc: %f Precision: %f | Recall: %f | Fscore: %f" % (accuracy, precision, recall, f1))
    print("Acc: %.4f Precision: %.4f | Recall: %.4f | Fscore: %.4f" % (accuracy, precision, recall, f1))
    # # if accuracy > 0.64:
    # if accuracy > 0.6568:
    #     pdb.set_trace()

    return accuracy, precision, recall, f1, label_true, label_pred


def ssgvqa_main(args, config, wandb_starttime):
    # GPU or CPU
    args.device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")  # sets device for model and PyTorch tensors
    cudnn.benchmark = True  # set to true only if inputs to model are fixed size; otherwise lot of computational overhead
    "os.getpid()函数是Python内置的用于获取当前进程ID的方法"
    print("\n", "# PID :", os.getpid())
    print("device =", args.device)

    #### fix the seed for reproducibility ####
    du_utils.fix_seed(args)

    #### Result path ####
    args.output_dir = f'./Results/{config["dataset"]["name"]}'
    args.test_result_file = config['dataset']['name'] + '_result.csv'
    du_utils.set_path(args, config)
    args.test_result_file = os.path.join(args.root_results, args.test_result_file)
    du_utils.make_csv(args, config)

    # # dataset
    print("Creating dataset")
    datasets = create_dataset(config['dataset']['name'], config)
    samplers = [None, None, None]
    # pdb.set_trace()
    train_loader, val_loader, test_loader = create_loader(datasets, samplers,
                                                          batch_size=[config['run']['batch_size_train'],
                                                                      config['run']['batch_size_test'],
                                                                      config['run']['batch_size_test']],
                                                          num_workers=[config['run']['num_workers'],
                                                                       config['run']['num_workers'],
                                                                       config['run']['num_workers']],
                                                          is_trains=[True, False, False],
                                                          collate_fns=[None, None, None]
                                                          )

    #### Model ####
    print("Creating model")
    model = Du_SSGVQA(config)

    # Move to GPU, if available
    model = model.to(args.device)

    "print model parameters"
    du_utils.model_param(model)
    # pdb.set_trace()

    # Initialize / load checkpoint
    if config['model']['checkpoint'] is None:
        ddd = 0
    else:
        print("loading from checkpoint")
        checkpoint = torch.load(config['model']['checkpoint'], map_location=str(args.device))
        print('Loaded checkpoint from %s.' % config['model']['checkpoint'])
        model.load_state_dict(checkpoint)


    # validation
    if args.validate:
        print('val')
    else:

        if config['dataset']['name'] == 'SSGVQA':
            # validate
            val_acc, _, _, _, _, _ = validate(
                args,
                val_loader=val_loader,
                model=model,
            )
            # test
            test_acc, test_precision, test_recall, test_fscore, label_true, label_pred = validate(
                args,
                val_loader=test_loader,
                model=model,
            )


        elif config['dataset']['name'] == 'EndoVis':
            # validate
            print("Test on EndoVis18-Val")
            val_acc, val_precision, val_recall, val_fscore, _, _ = validate(
                args,
                val_loader=val_loader,
                model=model,
            )
            # test
            print("Test on EndoVis17")
            test_acc, test_precision, test_recall, test_fscore, label_true, label_pred = validate(
                args,
                val_loader=test_loader,
                model=model,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SSGQA VQA Classification")

    parser.add_argument("--config", default="./configs/task/ssgvqa.yaml")
    parser.add_argument('--ex_name', default='classify', type=str)
    parser.add_argument('--dataset', default='name', type=str)
    parser.add_argument('--wandb', default=False)
    parser.add_argument('--seed', default=2025, type=int)
    parser.add_argument('--lr', default=0.0001, type=float)
    parser.add_argument('--top_k', default=2, type=int)
    parser.add_argument('--num_experts', default=2, type=int)
    parser.add_argument('--Device', default='Device', type=str)
    parser.add_argument('--checkpoint', default="./configs/task/ssgvqa.yaml")

    # Training parameters
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=80,
        help="number of epochs to train for (if early stopping is not triggered).",
    )  # 80, 26
    parser.add_argument("--batch_size_train", type=int, default=64, help="batch_size")

    parser.add_argument("--validate", default=False, help="When only validation required False/True")
    args = parser.parse_args()

    # 配置参数
    config = wandb.config
    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    config['dataset']['name'] = args.dataset
    config['run']['max_epochs'] = args.max_epochs
    config['run']['optimizer']['lr'] = args.lr
    config['run']['batch_size_train'] = args.batch_size_train
    config['model']['top_k'] = args.top_k
    config['model']['num_experts'] = args.num_experts
    config['model']['checkpoint'] = args.checkpoint
    config = du_utils.update_config(config)

    wandb_starttime = datetime.now().strftime('%Y%m%d-%H%M')
    if args.wandb:
        # Init wandb
        if config['dataset']['name'] == 'SSGVQA':
            wandb.init(project='Du-SurgicalVQA', config=config, name=wandb_starttime, save_code=True)
        elif config['dataset']['name'] == 'EndoVis':
            wandb.init(project='RaHF-EndoVis', config=config, name=wandb_starttime, save_code=True)

    du_utils.print_config(config)
    du_utils.print_args(args)
    ssgvqa_main(args, config, wandb_starttime)

