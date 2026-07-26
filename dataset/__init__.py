import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import pdb

from dataset.ssgvqa_dataset import *
from dataset.EndoVis_dataset import *
from dataset.randaugment import RandomAugment


def create_dataset(dataset, config):
    normalize = transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711))

    train_transform = transforms.Compose([
        # transforms.RandomResizedCrop(config['dataset']['image_res'], scale=(0.5, 1.0), interpolation=Image.BICUBIC),
        transforms.Resize((224, 224), interpolation=Image.BICUBIC),
        transforms.RandomHorizontalFlip(),
        # RandomAugment(2, 7, isPIL=True, augs=['Identity', 'AutoContrast', 'Equalize', 'Brightness', 'Sharpness',
        #                                       'ShearX', 'ShearY', 'TranslateX', 'TranslateY', 'Rotate']),
        RandomAugment(2, 7, isPIL=True, augs=['Identity', 'Contrast', 'Equalize', 'Brightness', 'Sharpness',
                                              'ShearX', 'ShearY', 'TranslateX', 'TranslateY', 'Rotate']),
        transforms.ToTensor(),
        normalize,
    ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        normalize,
    ])
    # pdb.set_trace()

    if dataset == 'SSGVQA':
        # train_dataset = SSGVQA_dataset(config['dataset']['train_QA'],
        #                                    train_transform,
        #                                    config['dataset']['img_root'],
        #                                    config['dataset']['box_root'],
        #                                    is_train=True
        #                                    )
        # val_dataset = SSGVQA_dataset(config['dataset']['val_QA'],
        #                                   test_transform,
        #                                   config['dataset']['img_root'],
        #                                   config['dataset']['box_root'],
        #                                   is_train=False
        #                                   )
        # test_dataset = SSGVQA_dataset(config['dataset']['test_QA'],
        #                                         test_transform,
        #                                         config['dataset']['img_root'],
        #                                         config['dataset']['box_root'],
        #                                         is_train=False
        #                                         )

        train_dataset = SSGVQA_dataset(config['dataset']['train_QA'],
                                       config['dataset']['train_hdf'],
                                       )
        val_dataset = SSGVQA_dataset(config['dataset']['val_QA'],
                                     config['dataset']['val_hdf'],
                                     )
        test_dataset = SSGVQA_dataset(config['dataset']['test_QA'],
                                      config['dataset']['test_hdf'],
                                      )
        print('SSGVQA train dataset QAs:', len(train_dataset))
        print('SSGVQA val dataset QAs  :', len(val_dataset))
        print('SSGVQA test dataset QAs :', len(test_dataset))
        return train_dataset, val_dataset, test_dataset
    elif dataset == 'EndoVis':
        train_dataset = EndoVis_dataset(config['dataset']['train_QA'],
                                        config['dataset']['train_hdf'],
                                        train_transform,
                                        is_train=True
                                        )
        val_dataset = EndoVis_dataset(config['dataset']['val_QA'],
                                      config['dataset']['val_hdf'],
                                      test_transform,
                                      is_train=True
                                      )
        test_dataset = EndoVis_dataset(config['dataset']['test_QA'],
                                       config['dataset']['test_hdf'],
                                       test_transform,
                                       is_train=False
                                       )
        print('SSGVQA train dataset QAs:', len(train_dataset))
        print('SSGVQA val dataset QAs  :', len(val_dataset))
        print('SSGVQA test dataset QAs :', len(test_dataset))
        return train_dataset, val_dataset, test_dataset


def SSGvqa_collate_fn(batch):
    global_feats = []
    local_feats = []
    questions = []
    labels = []

    for item in batch:
        global_feats.append(item[0])  # 全局特征
        local_feats.append(item[1])  # 局部特征
        questions.append(item[2])  # 问题（字符串）
        labels.append(item[3])  # 标签

    # 将特征转为 Tensor，问题保留为列表（字符串）
    global_feats = torch.stack(global_feats)
    local_feats = torch.stack(local_feats)
    labels = torch.tensor(labels, dtype=torch.long)

    return global_feats, local_feats, questions, labels


def create_loader(datasets, samplers, batch_size, num_workers, is_trains, collate_fns):
    loaders = []
    for dataset, sampler, bs, n_worker, is_train, collate_fn in zip(datasets, samplers, batch_size, num_workers,
                                                                    is_trains, collate_fns):
        if is_train:
            shuffle = (sampler is None)
            drop_last = True
        else:
            shuffle = False
            drop_last = False
        loader = DataLoader(
            dataset,
            batch_size=bs,
            num_workers=n_worker,
            pin_memory=True,
            sampler=sampler,
            shuffle=shuffle,
            collate_fn=collate_fn,
            drop_last=drop_last,
        )
        loaders.append(loader)
    return loaders

