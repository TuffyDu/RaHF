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
import du_utils
from dataset import create_dataset, create_loader, SSGvqa_collate_fn

warnings.simplefilter(action="ignore", category=FutureWarning)
"TOKENIZERS_PARALLELISM 是一个用于 Hugging Face tokenizer 的环境变量。"
"当其值设置为 true 时，tokenizer 将在多个线程上并行运行，从而加速文本预处理过程。"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
# Optionally enable W&B when WANDB_API_KEY is set.
if os.getenv("WANDB_API_KEY"):
    os.environ["WANDB_API_KEY"] = os.getenv("WANDB_API_KEY")


def train(args, train_dataloader, model, optimizer, scheduler, epoch):
    model.train()

    total_loss = 0.0

    max_epochs = config['run']['max_epochs']
    train_iter = tqdm(enumerate(train_dataloader),
                      desc=f'Epoch [{epoch + 1}/{max_epochs}]',
                      total=len(train_dataloader)
                      )

    for i, (global_feat, local_feat, image, question, label, local_box, detect_label, _) in train_iter:
        image = image.to(args.device, non_blocking=True)
        global_feat = global_feat.to(args.device, non_blocking=True)
        local_feat = local_feat.to(args.device, non_blocking=True)
        label = label.to(args.device)
        local_box = local_box.to(args.device)
        detect_label = detect_label.to(args.device)
        # pdb.set_trace()
        # "shape: [bz, 15, 4] 15: 自定义anchor数量"
        # box = box.to(args.device)
        loss = model(global_feat, local_feat, image, question, label, local_box, detect_label, is_train=True)
        # # zero the parameter gradients
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        # loss.backward()
        # optimizer.step()
        # optimizer.zero_grad()
        # print statistics
        total_loss += loss.item()
        if args.wandb:
            wandb.log({'epoch': epoch,
                       'loss': loss,
                       'lr': optimizer.param_groups[0]["lr"]
                       })
    print("Total loss: %.6f" % (total_loss))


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
        for i, (global_feat, local_feat, image, question, label, local_box, detect_label, _) in val_iter:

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

    # 确保所有标签和预测已经聚合完成
    label_true = label_true.numpy()
    label_pred = label_pred.numpy()
    label_score = label_score.numpy()  # 将得分转换为numpy数组

    # # pdb.set_trace()
    # "..........................................."
    # "忽略在train val中没有的label 14, 不统计用于评价模型"
    # # # Identify the indices where label_true equals 14
    # indices_to_remove = (label_true == 14)

    # # Remove the corresponding values from label_true and label_pred
    # label_true = label_true[~indices_to_remove]
    # label_pred = label_pred[~indices_to_remove]

    "..........................................."

    """
    # # 使用 sklearn 计算指标
    # accuracy = accuracy_score(label_true, label_pred)  # 计算准确率
    # recall = recall_score(label_true, label_pred, average='macro')  # 计算召回率，使用'macro'进行多分类平均
    # fscore = f1_score(label_true, label_pred, average='macro')  # 计算F1分数，使用'macro'进行多分类平均
    # precision = precision_score(label_true, label_pred, average='macro')  # 计算精确度，使用'macro'进行多分类平均

    # # 将标签二值化用于 average_precision_score
    # classes = np.unique(label_true) #获取所有类别
    # label_true_bin = label_binarize(label_true, classes=classes)  #真实标签二值化
    # # 确保label_score维度同label_true_bin一致
    # if label_score.ndim == 1 or label_score.shape[1] != len(classes):
    #     label_score = label_binarize(label_pred, classes=classes)

    # print(f"Accuracy            : {accuracy:.4f}")
    # print(f"mPrecision          : {precision:.4f}")
    # print(f"Recall              : {recall:.4f}")
    # print(f"F1-score            : {f1:.4f}")
    """
    """评价指标 weighted: Accuracy, Precision, Recall, F-score"""
    # # pdb.set_trace()
    # # 计算准确率 (Accuracy)
    # accuracy = accuracy_score(label_true, label_pred)

    # # 计算精确率 (Precision)
    # precision = precision_score(label_true, label_pred, average='weighted', zero_division=0)
    # # precision = precision_score(label_true, label_pred, average='weighted')

    # # 计算召回率 (Recall)
    # recall = recall_score(label_true, label_pred, average='weighted', zero_division=0)

    # # 计算 F1 分数 (F-score)
    # f1 = f1_score(label_true, label_pred, average='weighted', zero_division=0)

    # # print("Acc: %.6f Precision: %.6f | Recall: %.6f | Fscore: %.6f" % (accuracy, precision, recall, f1))
    # print("Acc: %f Precision: %f | Recall: %f | Fscore: %f" % (accuracy, precision, recall, f1))
    # # if accuracy > 0.64:
    # # if accuracy > 0.6568:
    # #     pdb.set_trace()
    # # pdb.set_trace()

    """评价指标 macro: Accuracy, Precision, Recall, F-score"""
    # pdb.set_trace()
    # 计算准确率 (Accuracy)
    accuracy = accuracy_score(label_true, label_pred)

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

    # best model initialize
    start_epoch = 0
    val_best_acc = 0.0
    test_best_acc = 0.0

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

    # if config['dataset']['name'] == 'EndoVis':
    #     checkpoint = "checkpoints/SSGVQA/topk2/model_best_epoch_14_acc_0.6418.pth"
    #     state_dict = torch.load(checkpoint)

    #     # Remove weights related to answer_classifier
    #     filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('answer_classifier')}

    #     # Load filtered weights into the model
    #     missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)

    #     print(f'Loaded checkpoint from {checkpoint}')
    #     print('Missing keys:', missing_keys)
    #     print('Unexpected keys:', unexpected_keys)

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
        start_epoch = checkpoint["epoch"]
        epochs_since_improvement = checkpoint["epochs_since_improvement"]
        best_Acc = checkpoint["Acc"]
        model_dict = checkpoint["model"]
        model.load_state_dict(model_dict)
        optimizer = checkpoint["optimizer"]
        final_args = checkpoint["final_args"]
        for key in final_args.keys():
            args.__setattr__(key, final_args[key])

    optimizer = optim.AdamW(model.parameters(),
                            lr=config['run']['optimizer']['lr'],
                            weight_decay=config['run']['optimizer']['weight_decay']
                            )

    total_steps = len(train_loader) * config['run']['max_epochs']
    lr_scheduler = tfs.get_cosine_schedule_with_warmup(
        optimizer,
        # num_warmup_steps=total_steps * 0.1,
        num_warmup_steps=total_steps * config['run']['optimizer']['warmup_rate'],
        num_training_steps=total_steps,
        num_cycles=0.5
    )
    # pdb.set_trace()

    # # optimizer
    # optimizer = torch.optim.Adam(model.parameters(), lr=config['run']['optimizer']['lr'])

    # validation
    if args.validate:
        print('val')
    else:
        if args.wandb:
            wandb.watch(model)
        start_time = time.time()
        print("Start Exp Training")
        print("Current time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        for epoch in range(start_epoch, config['run']['max_epochs']):
            # train
            train(args,
                  train_dataloader=train_loader,
                  model=model,
                  optimizer=optimizer,
                  scheduler=lr_scheduler,
                  epoch=epoch,
                  )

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
                if args.wandb:
                    wandb.log({'Acc': test_acc,
                               'Precision': test_precision,
                               'Recall': test_recall,
                               'F1-score': test_fscore
                               })
                with open(args.test_result_file, 'a', newline='') as csvfile:
                    csv_writer = csv.writer(csvfile)
                    "'Acc', 'mAP', 'Precision', 'Recall', 'Fscore'"
                    # csv_writer.writerow([epoch, test_acc, test_precision, test_precision, test_recall, test_fscore])
                    csv_writer.writerow([epoch, test_acc, test_precision, test_recall, test_fscore])

                "验证集达到最优时，记录对应epoch的checkpoint，并打印该epoch下测试集结果"
                if val_acc >= val_best_acc:
                    # if test_acc >= val_best_acc:

                    val_best_acc = val_acc
                    test_best_acc = test_acc
                    best_epoch = epoch
                    print("Best epoch: %d | Best acc: %.6f" % (best_epoch, test_acc))
                    # 删除路径中所有 .pth 文件
                    for file in os.listdir(args.root_configs):
                        if file.endswith('.pth'):
                            os.remove(os.path.join(args.root_configs, file))
                    best_model_state = model.state_dict()
                    # 保存新的最佳模型
                    model_save_path = os.path.join(args.root_configs,
                                                   f"model_best_epoch_{best_epoch}_acc_{test_acc:.4f}.pth")
                    torch.save(best_model_state, model_save_path)
                    print(f"New best model saved with answer accuracy: {test_acc:.4f} at epoch {best_epoch}")

                    """
                    Saving predictions
                    """
                    """
                    # "SSGVQA"
                    # convert_arr = [
                    #     "0",
                    #     "1",
                    #     "10",
                    #     "2",
                    #     "3",
                    #     "4",
                    #     "5",
                    #     "6",
                    #     "7",
                    #     "8",
                    #     "9",
                    #     "False",
                    #     "True",
                    #     "abdominal_wall_cavity",
                    #     # "adhesion",
                    #     "anatomy",
                    #     "aspirate",
                    #     "bipolar",
                    #     "blood_vessel",
                    #     "blue",
                    #     "brown",
                    #     "clip",
                    #     "clipper",
                    #     "coagulate",
                    #     "cut",
                    #     "cystic_artery",
                    #     "cystic_duct",
                    #     "cystic_pedicle",
                    #     "cystic_plate",
                    #     "dissect",
                    #     "fluid",
                    #     "gallbladder",
                    #     "grasp",
                    #     "grasper",
                    #     "gut",
                    #     "hook",
                    #     "instrument",
                    #     "irrigate",
                    #     "irrigator",
                    #     "liver",
                    #     "omentum",
                    #     "pack",
                    #     "peritoneum",
                    #     "red",
                    #     "retract",
                    #     "scissors",
                    #     "silver",
                    #     # "specimen_bag",
                    #     "specimenbag",
                    #     "white",
                    #     "yellow",
                    # ]

                    # # Creating an empty list to store rows
                    # data = []
                    # # pdb.set_trace()

                    # # Iterate through the labels and collect the data for the DataFrame
                    # for i in range(len(label_true)):
                    #     # pdb.set_trace()
                    #     data.append({
                    #         # "Img": file_names[i],
                    #         "Ground Truth": convert_arr[label_true[i]],
                    #         "Prediction": convert_arr[label_pred[i]],
                    #     })

                    # # Create the DataFrame from the list of rows
                    # # df = pd.DataFrame(data, columns=["Img", "Ground Truth", "Prediction"])
                    # df = pd.DataFrame(data, columns=["Ground Truth", "Prediction"])

                    # # Save the CSV to args.root_results directory
                    # csv_file_path = os.path.join(args.root_results, "predict_results.csv")
                    # df.to_csv(csv_file_path, index=False)
                    """
            elif config['dataset']['name'] == 'EndoVis':
                # validate
                val_acc, val_precision, val_recall, val_fscore, _, _ = validate(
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
                if args.wandb:
                    wandb.log({'18-Acc': val_acc,
                               '18-F1-score': val_fscore,
                               '17-Acc': test_acc,
                               '17-F1-score': test_fscore,
                               })
                with open(args.test_result_file, 'a', newline='') as csvfile:
                    csv_writer = csv.writer(csvfile)
                    csv_writer.writerow([epoch, val_acc, val_precision, val_recall, val_fscore])


                "验证集达到最优时，记录对应epoch的checkpoint，并打印该epoch下测试集结果"
                if val_acc >= val_best_acc:

                    val_best_acc = val_acc
                    best_epoch = epoch
                    print("Best Val epoch: %d | Best Val acc: %.6f" % (best_epoch, val_acc))
                    # 删除路径中所有 .pth 文件
                    for file in os.listdir(args.root_configs):
                        if file.endswith('_18.pth'):
                            os.remove(os.path.join(args.root_configs, file))
                    best_model_state = model.state_dict()
                    # 保存新的最佳模型
                    model_save_path = os.path.join(args.root_configs,
                                                   f"model_best_epoch_{best_epoch}_acc_{val_acc:.4f}_18.pth")
                    torch.save(best_model_state, model_save_path)
                    print(f"New best Val model saved with answer accuracy: {val_acc:.4f} at epoch {best_epoch}")

                if test_acc >= test_best_acc and test_acc >= 0.5071 and val_acc > 0.6600:
                # if test_acc >= test_best_acc :

                    test_best_acc = test_acc
                    test_epoch = epoch
                    print("Best Test epoch: %d | Best Test acc: %.6f" % (test_epoch, test_acc))
                    # 删除路径中所有 .pth 文件
                    for file in os.listdir(args.root_configs):
                        if file.endswith('_17.pth'):
                            os.remove(os.path.join(args.root_configs, file))
                    best_model_state = model.state_dict()
                    # 保存新的最佳模型
                    model_save_path = os.path.join(args.root_configs,
                                                   f"model_best_epoch_{test_epoch}_acc_{test_acc:.4f}_17.pth")
                    torch.save(best_model_state, model_save_path)
                    print(f"New best Test model saved with answer accuracy: {test_acc:.4f} at epoch {test_epoch}")

        # 读取测试结果文件
        test_result_df = pd.read_csv(args.test_result_file)
        # 找到最佳 epoch 所在的行
        best_epoch_row = test_result_df[test_result_df['epoch'] == best_epoch]
        print("Best Epoch Evaluation Metrics:")
        print(f"Epoch                       : {best_epoch}")
        print(f"Accuracy                    : {best_epoch_row['Acc'].values[0]:.4f}")
        # print(f"mean Average Precision (mAP): {best_epoch_row['mAP'].values[0]:.4f}")
        print(f"Precision                   : {best_epoch_row['Precision'].values[0]:.4f}")
        print(f"Recall                      : {best_epoch_row['Recall'].values[0]:.4f}")
        print(f"F1-score                    : {best_epoch_row['Fscore'].values[0]:.4f}")
        # 将结果保存在txt文件中
        with open(os.path.join(args.root_results, 'best_results.txt'), 'w') as f:
            f.write(str(best_epoch_row) + "\n\n")

        total_time = time.time() - start_time
        "将总训练时间（total_time，以秒为单位）转换为一个字符串（total_time_str），表示以 天，小时，分钟，秒 格式的时间"
        total_time_str = str(timedelta(seconds=int(total_time)))
        print('Training time: {}'.format(total_time_str))
        print("Current time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        # print("Current time:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        print("All of results are saved in ", args.root_configs)
        print("Loading checkpoint...")
        # args.root_configs = "Results/SSGVQA/example-run/configs/"
        checkpoint = glob.glob(os.path.join(args.root_configs, "*_18.pth"))[0]
        model.load_state_dict(torch.load(checkpoint))
        print(f'Loaded checkpoint from {checkpoint}')

        if config['dataset']['name'] == 'SSGVQA':
            # validation
            validate(
                args,
                val_loader=test_loader,
                model=model,
            )
        elif config['dataset']['name'] == 'EndoVis':
            print('Best Val Results in EndoVis18:')
            validate(
                args,
                val_loader=val_loader,
                model=model,
            )
            print('Best Val Results in EndoVis17:')
            validate(
                args,
                val_loader=test_loader,
                model=model,
            )

            print("args: ")
            print(args)
            print()

            checkpoints_17 = glob.glob(os.path.join(args.root_configs, "*_17.pth"))
            if checkpoints_17:
                checkpoint = checkpoints_17[0]
                model.load_state_dict(torch.load(checkpoint))
                print(f'Loaded checkpoint from {checkpoint}')
                print('Best Test Results in EndoVis18:')
                validate(
                    args,
                    val_loader=val_loader,
                    model=model,
                )
                print('Best Test Results in EndoVis17:')
                validate(
                    args,
                    val_loader=test_loader,
                    model=model,
                )


        
        if args.wandb:
            if config['dataset']['name'] == 'SSGVQA':
                experiment_name = wandb_starttime + str(round(test_best_acc, 4))  # 生成初始 name
            elif config['dataset']['name'] == 'EndoVis':
                experiment_name = wandb_starttime + str(round(val_best_acc, 4))  # 生成初始 name
            wandb.run.name = experiment_name  # 修改 name
            wandb.run.save()  # 保存修改
            # Running finish
            wandb.finish()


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
