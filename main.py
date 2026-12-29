import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import StatusDataset, SiameseStatusDataset, TripletStatusDataset, image_index
from networks import EnhancedEmbeddingNet, EnhancedSiameseNet, EnhancedTripletNet
from losses import ContrastiveLoss, TripletLoss
from trainer import fit
import random
import numpy as np
import argparse
import os


def main():

    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

    # 命令行参数配置
    parser = argparse.ArgumentParser(description='状态标签检测 - 复杂光照条件下孪生网络')

    # --- 修改 1：数据集路径使用 os.path.join 拼接 ---
    parser.add_argument('--dataset-path', type=str,
                        default=os.path.join(ROOT_DIR, 'datasets'),
                        help='数据集路径')

    parser.add_argument('--batch-size', type=int, default=32, help='批量大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.0001, help='学习率')
    parser.add_argument('--margin', type=float, default=1.0, help='损失函数边距')
    parser.add_argument('--model-type', type=str, choices=['siamese', 'triplet'],
                        default='siamese', help='模型类型')
    parser.add_argument('--cuda', action='store_true', default=torch.cuda.is_available(),
                        help='是否使用GPU')
    parser.add_argument('--max-samples-per-class', type=int, default=float('inf'),
                        help='每类最大样本数')

    # --- 修改 2：模型保存路径使用 os.path.join 拼接 ---
    parser.add_argument('--save-model', type=str,
                        default=os.path.join(ROOT_DIR, 'saved_models', 'siamese_model.pth'),
                        help='模型保存路径')

    parser.add_argument('--resume', type=str, default=None, help='继续训练的模型路径')

    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--no-pretrained', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 2 or args.epochs < 1 or args.workers < 0:
        parser.error('batch-size >= 2, epochs >= 1, workers >= 0')
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # 确保保存目录存在
    os.makedirs(os.path.dirname(args.save_model) or '.', exist_ok=True)


    # 数据预处理 - 增强光照鲁棒性
    # ColorJitter: 随机改变亮度、对比度、饱和度，模拟复杂光照环境
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        # transforms.RandomHorizontalFlip(p=0.5),  <-- 数字/文字通常不对称，因此不进行水平翻转
        # transforms.RandomVerticalFlip(p=0.2),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2), # 随机锐化
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载数据集（限制每类最多max_samples_per_class张）
    index = image_index(args.dataset_path)
    print(f"类别 ({len(index)}): {sorted(index)}")
    embedding = EnhancedEmbeddingNet(pretrained=not (args.no_pretrained or args.resume))
    if args.model_type == 'siamese':
        wrapper = SiameseStatusDataset
        model = EnhancedSiameseNet(embedding)
        loss_fn = ContrastiveLoss(args.margin)
    else:
        wrapper = TripletStatusDataset
        model = EnhancedTripletNet(embedding)
        loss_fn = TripletLoss(args.margin)

    def loader(mode, transform):
        dataset = wrapper(StatusDataset(args.dataset_path, transform,
                                        args.max_samples_per_class, mode=mode, index=index))
        print(f"{mode}: {len(dataset)}")
        training = mode == 'train'
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                          drop_last=training and len(dataset) % args.batch_size == 1,
                          num_workers=args.workers, persistent_workers=args.workers > 0,
                          pin_memory=args.cuda)

    train_loader = loader('train', transform_train)
    val_loader = loader('val', transform_test)
    del index
    if args.cuda:
        model = model.cuda()

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    start_epoch = 0
    best = float('inf')
    classes = train_loader.dataset.status_dataset.classes
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        if checkpoint.get('classes', classes) != classes or checkpoint.get('model_type', args.model_type) != args.model_type:
            raise ValueError('检查点的类别或模型类型不同')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            scheduler.T_max = args.epochs
        best = checkpoint.get('best_loss', best)
        del checkpoint

    def save(epoch, val_loss):
        nonlocal best
        improved = val_loss < best
        best = min(best, val_loss)
        state = dict(epoch=epoch, classes=classes, model_type=args.model_type,
                     model_state_dict=model.state_dict(), best_loss=best,
                     scheduler_state_dict=scheduler.state_dict(),
                     optimizer_state_dict=optimizer.state_dict())
        paths = [args.save_model]
        if improved:
            paths.append(os.path.splitext(args.save_model)[0] + '.best.pth')
        for path in paths:
            torch.save(state, path + '.tmp')
            os.replace(path + '.tmp', path)

    fit(train_loader, val_loader, model, loss_fn, optimizer, scheduler,
        args.epochs, args.cuda, log_interval=10, metrics=[], start_epoch=start_epoch,
        on_epoch_end=save)


if __name__ == '__main__':
    main()
