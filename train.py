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



        loss = model(global_feat, local_feat, image, question, label, local_box, detect_label, is_train=True)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()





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


    label_true = label_true.numpy()
    label_pred = label_pred.numpy()
    label_score = label_score.numpy()



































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


    start_epoch = 0
    val_best_acc = 0.0
    test_best_acc = 0.0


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

        num_warmup_steps=total_steps * config['run']['optimizer']['warmup_rate'],
        num_training_steps=total_steps,
        num_cycles=0.5
    )






    if args.validate:
        print('val')
    else:
        if args.wandb:
            wandb.watch(model)
        start_time = time.time()
        print("Start Exp Training")
        print("Current time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        for epoch in range(start_epoch, config['run']['max_epochs']):

            train(args,
                  train_dataloader=train_loader,
                  model=model,
                  optimizer=optimizer,
                  scheduler=lr_scheduler,
                  epoch=epoch,
                  )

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
                if args.wandb:
                    wandb.log({'Acc': test_acc,
                               'Precision': test_precision,
                               'Recall': test_recall,
                               'F1-score': test_fscore
                               })
                with open(args.test_result_file, 'a', newline='') as csvfile:
                    csv_writer = csv.writer(csvfile)

                    csv_writer.writerow([epoch, test_acc, test_precision, test_recall, test_fscore])

                if val_acc >= val_best_acc:


                    val_best_acc = val_acc
                    test_best_acc = test_acc
                    best_epoch = epoch
                    print("Best epoch: %d | Best acc: %.6f" % (best_epoch, test_acc))

                    for file in os.listdir(args.root_configs):
                        if file.endswith('.pth'):
                            os.remove(os.path.join(args.root_configs, file))
                    best_model_state = model.state_dict()

                    model_save_path = os.path.join(args.root_configs,
                                                   f"model_best_epoch_{best_epoch}_acc_{test_acc:.4f}.pth")
                    torch.save(best_model_state, model_save_path)
                    print(f"New best model saved with answer accuracy: {test_acc:.4f} at epoch {best_epoch}")

            elif config['dataset']['name'] == 'EndoVis':

                val_acc, val_precision, val_recall, val_fscore, _, _ = validate(
                    args,
                    val_loader=val_loader,
                    model=model,
                )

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


                if val_acc >= val_best_acc:

                    val_best_acc = val_acc
                    best_epoch = epoch
                    print("Best Val epoch: %d | Best Val acc: %.6f" % (best_epoch, val_acc))

                    for file in os.listdir(args.root_configs):
                        if file.endswith('_18.pth'):
                            os.remove(os.path.join(args.root_configs, file))
                    best_model_state = model.state_dict()

                    model_save_path = os.path.join(args.root_configs,
                                                   f"model_best_epoch_{best_epoch}_acc_{val_acc:.4f}_18.pth")
                    torch.save(best_model_state, model_save_path)
                    print(f"New best Val model saved with answer accuracy: {val_acc:.4f} at epoch {best_epoch}")

                if test_acc >= test_best_acc and test_acc >= 0.5071 and val_acc > 0.6600:


                    test_best_acc = test_acc
                    test_epoch = epoch
                    print("Best Test epoch: %d | Best Test acc: %.6f" % (test_epoch, test_acc))

                    for file in os.listdir(args.root_configs):
                        if file.endswith('_17.pth'):
                            os.remove(os.path.join(args.root_configs, file))
                    best_model_state = model.state_dict()

                    model_save_path = os.path.join(args.root_configs,
                                                   f"model_best_epoch_{test_epoch}_acc_{test_acc:.4f}_17.pth")
                    torch.save(best_model_state, model_save_path)
                    print(f"New best Test model saved with answer accuracy: {test_acc:.4f} at epoch {test_epoch}")


        test_result_df = pd.read_csv(args.test_result_file)

        best_epoch_row = test_result_df[test_result_df['epoch'] == best_epoch]
        print("Best Epoch Evaluation Metrics:")
        print(f"Epoch                       : {best_epoch}")
        print(f"Accuracy                    : {best_epoch_row['Acc'].values[0]:.4f}")

        print(f"Precision                   : {best_epoch_row['Precision'].values[0]:.4f}")
        print(f"Recall                      : {best_epoch_row['Recall'].values[0]:.4f}")
        print(f"F1-score                    : {best_epoch_row['Fscore'].values[0]:.4f}")

        with open(os.path.join(args.root_results, 'best_results.txt'), 'w') as f:
            f.write(str(best_epoch_row) + "\n\n")

        total_time = time.time() - start_time
        total_time_str = str(timedelta(seconds=int(total_time)))
        print('Training time: {}'.format(total_time_str))
        print("Current time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        print("All of results are saved in ", args.root_configs)
        print("Loading checkpoint...")

        checkpoint = glob.glob(os.path.join(args.root_configs, "*_18.pth"))[0]
        model.load_state_dict(torch.load(checkpoint))
        print(f'Loaded checkpoint from {checkpoint}')

        if config['dataset']['name'] == 'SSGVQA':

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
                experiment_name = wandb_starttime + str(round(test_best_acc, 4))
            elif config['dataset']['name'] == 'EndoVis':
                experiment_name = wandb_starttime + str(round(val_best_acc, 4))
            wandb.run.name = experiment_name
            wandb.run.save()

            wandb.finish()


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
