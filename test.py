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


import du_utils
from dataset import create_dataset, create_loader, SSGvqa_collate_fn

warnings.simplefilter(action="ignore", category=FutureWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "true"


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


    label_true = label_true.numpy()
    label_pred = label_pred.numpy()
    label_score = label_score.numpy()


    class_indices = {
        'organ': [0],
        'surgical_actions': list(range(1, 14)),
        'spatial_locations': list(range(14, 18)),
        'tools': list(range(18, 26))
    }


    results = {}


    for class_name, indices in class_indices.items():

        mask = np.isin(label_true, indices)


        true_filtered = label_true[mask]
        pred_filtered = label_pred[mask]


        acc = accuracy_score(true_filtered, pred_filtered)
        _, _, f1, _ = precision_recall_fscore_support(true_filtered, pred_filtered, average='macro', zero_division = 0)


        count = len(true_filtered)


        results[class_name] = {
            'accuracy': acc,
            'f1_score': f1,
            'sample_count': count
        }


    for k, v in results.items():
        print(f"Class: {k}")
        print(f"  Sample Count: {v['sample_count']}")
        print(f"  Accuracy: {v['accuracy']:.4f}")
        print(f"  F1-score: {v['f1_score']:.4f}\n")



    accuracy = accuracy_score(label_true, label_pred)


    precision, recall, f1, _ = precision_recall_fscore_support(label_true, label_pred, average='macro', zero_division = 0)



    print("Acc: %.4f Precision: %.4f | Recall: %.4f | Fscore: %.4f" % (accuracy, precision, recall, f1))




    return accuracy, precision, recall, f1, label_true, label_pred


def ssgvqa_main(args, config, wandb_starttime):

    args.device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    cudnn.benchmark = True
    print("\n", "# PID :", os.getpid())
    print("device =", args.device)


    du_utils.fix_seed(args)


    args.output_dir = f'./Results/{config["dataset"]["name"]}'
    args.test_result_file = config['dataset']['name'] + '_result.csv'
    du_utils.set_path(args, config)
    args.test_result_file = os.path.join(args.root_results, args.test_result_file)
    du_utils.make_csv(args, config)


    print("Creating dataset")
    datasets = create_dataset(config['dataset']['name'], config)
    samplers = [None, None, None]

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


    print("Creating model")
    model = Du_SSGVQA(config)


    model = model.to(args.device)

    du_utils.model_param(model)



    if config['model']['checkpoint'] is None:
        ddd = 0
    else:
        print("loading from checkpoint")
        checkpoint = torch.load(config['model']['checkpoint'], map_location=str(args.device))
        print('Loaded checkpoint from %s.' % config['model']['checkpoint'])
        model.load_state_dict(checkpoint)



    if args.validate:
        print('val')
    else:

        if config['dataset']['name'] == 'SSGVQA':

            val_acc, _, _, _, _, _ = validate(
                args,
                val_loader=val_loader,
                model=model,
            )

            test_acc, test_precision, test_recall, test_fscore, label_true, label_pred = validate(
                args,
                val_loader=test_loader,
                model=model,
            )


        elif config['dataset']['name'] == 'EndoVis':

            print("Test on EndoVis18-Val")
            val_acc, val_precision, val_recall, val_fscore, _, _ = validate(
                args,
                val_loader=val_loader,
                model=model,
            )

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
    parser.add_argument('--dataset', default='EndoVis', type=str)
    parser.add_argument('--wandb', default=False)
    parser.add_argument('--seed', default=2025, type=int)
    parser.add_argument('--lr', default=0.0001, type=float)
    parser.add_argument('--top_k', default=4, type=int)
    parser.add_argument('--num_experts', default=4, type=int)
    parser.add_argument('--Device', default='Device', type=str)
    parser.add_argument('--checkpoint', default="./configs/task/ssgvqa.yaml")


    parser.add_argument(
        "--max_epochs",
        type=int,
        default=50,
        help="number of epochs to train for (if early stopping is not triggered).",
    )
    parser.add_argument("--batch_size_train", type=int, default=32, help="batch_size")

    parser.add_argument("--validate", default=False, help="When only validation required False/True")
    args = parser.parse_args()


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

        if config['dataset']['name'] == 'SSGVQA':
            wandb.init(project='RaHF-SurgicalVQA', config=config, name=wandb_starttime, save_code=True)
        elif config['dataset']['name'] == 'EndoVis':
            wandb.init(project='RaHF-EndoVis', config=config, name=wandb_starttime, save_code=True)

    du_utils.print_config(config)
    du_utils.print_args(args)
    ssgvqa_main(args, config, wandb_starttime)

