"""
Project: RaHF
-----
Anonymous code release for peer review.
"""
import torch
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import average_precision_score
from sklearn.metrics import precision_recall_fscore_support


class AverageMeter(object):
    """
    Keeps track of most recent, average, sum, and count of a metric.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(
    checkpoint_dir,
    epoch,
    epochs_since_improvement,
    model,
    optimizer,
    metrics,
    is_best,
    final_args,
):
    """
    Saves model checkpoint.

    :param data_name: base name of processed dataset
    :param epoch: epoch number
    :param epochs_since_improvement: number of epochs since last improvement in BLEU-4 score
    :param model: model
    :param optimizer: optimizer to update model's weights
    :param bleu4: validation BLEU-4 score for this epoch
    :param is_best: is this checkpoint the best so far?
    """
    state = {
        "epoch": epoch,
        "epochs_since_improvement": epochs_since_improvement,
        "metrics": metrics,
        "model": model,
        "optimizer": optimizer,
        "final_args": final_args,
    }
    filename = checkpoint_dir + "Best.pth.tar"
    torch.save(state, filename)


def save_clf_checkpoint(
    checkpoint_dir, epoch, epochs_since_improvement, model, optimizer, Acc, final_args
):
    """
    Saves model checkpoint.
    """
    state = {
        "epoch": epoch,
        "epochs_since_improvement": epochs_since_improvement,
        "Acc": Acc,
        "model": model.state_dict(),
        "optimizer": optimizer,
        "final_args": final_args,
    }
    filename = checkpoint_dir + "Best.pth.tar"
    torch.save(state, filename)


def accuracy(scores, targets, k):
    """
    Computes top-k accuracy, from predicted and true labels.

    :param scores: scores from the model
    :param targets: true labels
    :param k: k in top-k accuracy
    :return: top-k accuracy
    """

    batch_size = targets.size(0)
    _, ind = scores.topk(k, 1, True, True)
    correct = ind.eq(targets.view(-1, 1).expand_as(ind))
    correct_total = correct.view(-1).float().sum()  # 0D tensor
    return correct_total.item() * (100.0 / batch_size)


def adjust_learning_rate(optimizer, shrink_factor):
    """
    Shrinks learning rate by a specified factor.

    :param optimizer: optimizer whose learning rate must be shrunk.
    :param shrink_factor: factor in interval (0, 1) to multiply learning rate with.
    """

    print("\nDECAYING learning rate.")
    for param_group in optimizer.param_groups:
        param_group["lr"] = param_group["lr"] * shrink_factor
    print("The new learning rate is %f\n" % (optimizer.param_groups[0]["lr"],))


def clip_gradient(optimizer, grad_clip):
    """
    Clips gradients computed during backpropagation to avoid explosion of gradients.

    :param optimizer: optimizer with the gradients to be clipped
    :param grad_clip: clip value
    """
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def calc_acc(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    return acc


def calc_classwise_acc(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred)
    classwise_acc = matrix.diagonal() / matrix.sum(axis=1)
    return classwise_acc


def calc_map(y_true, y_scores):
    mAP = average_precision_score(y_true, y_scores, average=None)
    return mAP


def calc_precision_recall_fscore(y_true, y_pred):
    precision, recall, fscore, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=1
    )
    return (precision, recall, fscore)


from sklearn.metrics import confusion_matrix
import numpy as np
import math


def eval_for_f1_et_all(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)  # 计算混淆矩阵

    ap = []  # 用于存储每个类的精度（precision）
    ar = []  # 用于存储每个类的召回率（recall）
    af1 = []  # 用于存储每个类的F1分数
    samples = []  # 用于存储每个类的样本数

    for i in range(len(cm)):  # 遍历每个类别
        if sum(cm[i, :]) != 0:  # 检查该类是否有样本
            samples.append(sum(cm[i, :]))  # 该类的样本数
            tp = cm[i][i]  # 真实正例中被正确分类的数量（True Positive）
            fn = sum(cm[i, :]) - tp  # 真实正例中被错误分类的数量（False Negative）
            fp = sum(cm[:, i]) - tp  # 真实负例中被错误分类为该类的数量（False Positive）
            tn = sum(sum(cm)) - fn - fp - tp  # 其他类别被正确分类的数量（True Negative）

            # 计算精度（Precision）
            if tp + fp > 0:
                precision = tp / (tp + fp)
            else:
                precision = 0

            # 计算召回率（Recall）
            if tp + fn > 0:
                recall = tp / (tp + fn)
            else:
                recall = 0

            # 计算F1分数
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0

            ap.append(precision)  # 保存精度
            ar.append(recall)  # 保存召回率
            af1.append(f1)  # 保存F1分数

    # 计算各类指标的宏平均
    mAP = np.mean(ap)  # 平均精度
    mAR = np.mean(ar)  # 平均召回率
    mAf1 = np.mean(af1)  # 平均F1分数

    # 计算加权F1分数（Weighted F1）
    wf1 = sum(([samples[i] * af1[i] for i in range(len(samples))])) / sum(samples)

    # 计算总体准确率（Overall Accuracy）
    oa = sum(cm.diagonal()) / sum(samples)

    return mAP, mAR, mAf1, wf1, oa
