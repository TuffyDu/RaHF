import argparse
import os
import yaml
import numpy as np
import random
import csv
from datetime import datetime, timedelta
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import matplotlib.pyplot as plt


def update_config(config):
    "Dataset for Pretrain or MVQA"
    if config['dataset']['name'] == 'endovis':
        with open('configs/dataset/Endovis.yaml', 'r') as file:
            dataset_config = yaml.safe_load(file)
    elif config['dataset']['name'] == 'PadChest-GR':
        with open('configs/dataset/PadChest_GR.yaml', 'r') as file:
            dataset_config = yaml.safe_load(file)
    elif config['dataset']['name'] == 'Mimic-cxr-diff':
        with open('configs/dataset/Mimic_cxr_diff.yaml', 'r') as file:
            dataset_config = yaml.safe_load(file)
    elif config['dataset']['name'] == 'SSGVQA':
        with open('configs/dataset/ssgvqa.yaml', 'r') as file:
            dataset_config = yaml.safe_load(file)
    elif config['dataset']['name'] == 'EndoVis':
        with open('configs/dataset/EndoVis.yaml', 'r') as file:
            dataset_config = yaml.safe_load(file)

    "Backbone for Text Encoder"
    if config['model']['Text_encoder']['name'] == 'biobert':
        with open('configs/biobert.yaml', 'r') as file:
            text_encoder_config = yaml.safe_load(file)
    elif config['model']['Text_encoder']['name'] == 'bert':
        with open('configs/text-encoder/bert.yaml', 'r') as file:
            text_encoder_config = yaml.safe_load(file)
    elif config['model']['Text_encoder']['name'] == 'cxr-bert-specialized':
        with open('configs/cxr_bert_specialized.yaml', 'r') as file:
            text_encoder_config = yaml.safe_load(file)


    # add dataset_config to config['dataset']
    config['dataset'].update(dataset_config.get('dataset', {}))
    # config['model']['Vision_encoder'].update(vision_encoder_config.get('Vision_encoder', {}))
    config['model']['Text_encoder'].update(text_encoder_config.get('Text_encoder', {}))
    return config

def make_csv(args, config):
    # open CSV and write header
    with open(args.test_result_file, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        if config['dataset']['name'] in ['endovis']:
            test_cvs_header = ['epoch', 'endoVis_18-Acc', 'endoVis_18-F-score', 'endoVis_18-Precision', 'endoVis_17-Acc', 'endoVis_17-F-score', 'endoVis_17-Precision']
        elif config['dataset']['name'] in ['PadChest-GR']:
            test_cvs_header = ['epoch', 'abnormal_Acc', 'abnormal_F1', 'abnormal_P',
                               'disease_Acc', 'disease_F1', 'disease_P']
        elif config['dataset']['name'] in ['Mimic-cxr-diff']:
            test_cvs_header = ['epoch', 'BLEU1', 'BLEU2', 'BLEU3', 'BLEU4', 'ROUGE_L', 'CIDEr', 'METEOR']
        elif config['dataset']['name'] in ['SSGVQA', 'EndoVis']:
            # test_cvs_header = ['epoch', 'Acc', 'mAcc', 'Recall', 'Precision', 'Fscore']
            test_cvs_header = ['epoch', 'Acc', 'Precision', 'Recall', 'Fscore']

        csv_writer.writerow(test_cvs_header)


def print_config(config):
    print("\nconfig:")
    for section, values in config.items():
        print(f"{section}:")
        for key, value in values.items():
            print(f"  {key}: {value}")

def print_args(args):
    print("\nargs:")
    for key, value in vars(args).items():
        print(f"{key}: {value}")

def set_path(args, config):
    nowtime = datetime.now().strftime('%Y%m%d-%H%M')
    args.root_configs = os.path.join(args.output_dir, nowtime + args.ex_name, 'configs')
    args.root_images = os.path.join(args.output_dir, nowtime + args.ex_name, 'images')
    args.root_results = os.path.join(args.output_dir, nowtime + args.ex_name, 'results')

    if os.path.exists(args.root_configs):
        print('Results saved in existed folder: ', os.path.join(nowtime, args.ex_name))
    else:
        print('Results saved in folder: ', os.path.join(nowtime, args.ex_name))
        os.makedirs(args.root_configs)
        os.makedirs(args.root_images)
        os.makedirs(args.root_results)

    "save config and args"
    # make a dict, combine config with args.__dict__
    config_and_args = {**config, **args.__dict__}
    yaml.dump(config_and_args, open(os.path.join(args.root_configs, 'config.yaml'), 'w'))

def print_module_parameters(model):
    print("Model Module-wise Parameters:")
    print("{:<30s} | {:<20s} | {:<20s}".format("Module", "Trainable Parameters", "Non-trainable Parameters"))
    print("-" * 80)
    for name, module in model.named_children():
        num_params = sum(p.numel() for p in module.parameters())
        num_trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        print("{:<30s} | {:<20.3f}M | {:<20.2f}M".format(name, num_params / 1e6, (num_params - (num_trainable_params))/ 1e6))
    print("-" * 80)

def model_param(model):
    print_module_parameters(model)
    print(f"\nTotal parameters in model: {sum(p.numel() for p in model.parameters()) / 1e9:.2f} B")
    print(f"Total trainable parameters in model: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e9:.2f}B\n")


def plot_metric_with_highlights(df, metric, save_path):
    # 提取指标值和对应的epoch
    values = df[metric].values
    epochs = df.index.values + 1  # 如果epoch从1开始

    # 查找最大值及其对应的epoch
    best_value = values.max()
    best_epoch = epochs[values.argmax()]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, values, label=metric, linestyle='-')

    # 高亮显示最大值，调整点的大小（s=100）并设置zorder以确保点在最前面显示
    plt.scatter(best_epoch, best_value, color='red', s=50, zorder=3)
    # 调整文本的位置（例如，将文本稍微上移）
    plt.text(best_epoch, best_value + 0.02 * best_value, f'{best_value:.2f}', color='red', ha='center', va='bottom')

    # plt.title(f'{metric} over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # 保存图表为SVG格式，以获得矢量图
    plt.savefig(f'{save_path}.svg', format='svg')
    plt.close()


def plot_all_metrics_with_highlights(df, save_path):
    plt.figure(figsize=(12, 8))

    # 定义每个指标的颜色
    colors = {'total_acc': 'blue', 'closed_acc': 'green', 'open_acc': 'red'}

    for metric, color in colors.items():
        values = df[metric].values
        epochs = df.index.values + 1
        best_value = values.max()
        best_epoch = epochs[values.argmax()]

        # 绘制指标曲线
        plt.plot(epochs, values, label=metric, linestyle='-', color=color)
        # plt.plot(epochs, values, label=metric, marker=markers[metric], linestyle='-', color=color)

        # 高亮显示最大值点
        plt.scatter(best_epoch, best_value, color=color, s=50, zorder=3)
        plt.text(best_epoch, best_value + 0.02 * best_value, f'{best_value:.2f}', color=color, ha='center', va='bottom')

    # plt.title('Metrics over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # 保存图表为SVG格式，以获得矢量图
    plt.savefig(f'{save_path}.svg', format='svg')
    plt.close()

def init_distributed_mode(args):
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print('Not using distributed mode')
        args.distributed = False
        return

    args.distributed = True

    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'
    print('| distributed init (rank {}, word {}): {}'.format(
        args.rank, args.world_size, args.dist_url), flush=True)
    torch.distributed.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                         world_size=args.world_size, rank=args.rank)
    torch.distributed.barrier()
    setup_for_distributed(args.rank == 0)

def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print

def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True

def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()

def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()

def fix_seed(args):
    seed = args.seed + get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True



