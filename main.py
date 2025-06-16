import argparse
import torch
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from sklearn.model_selection import train_test_split
import numpy as np
import random
import matplotlib.pyplot as plt
import utils
from utils import str2bool
import get_data
from datasets import Signal
import models
from load_log import load_log
from Confusion import show_confusion
from gpt_tsne import gpttsne


# 设置参数
def get_parser():
    """Get default arguments."""
    parser = argparse.ArgumentParser()

    # general configuration 设置随机种子
    parser.add_argument("--seed", type=int, default=28096)
    parser.add_argument('--num_workers', type=int, default=2)

    # data loading related  载入参数集
    parser.add_argument('--data_dir', type=str, default='./data/')
    parser.add_argument('--signal_size', type=str, default=4000)
    parser.add_argument('--train_test_ratio', type=float, default=0.8, help="训练集占比")

    # training related     训练相关参数
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--target_clf_batch_size', type=int, default=64)
    parser.add_argument('--n_epoch', type=int, default=3000)
    parser.add_argument('--early_stop', type=int, default=0, help="Early stopping")
    parser.add_argument('--epoch_based_training', type=str2bool, default=False,
                        help="Epoch-based training / Iteration-based training")
    parser.add_argument("--n_iter_per_epoch", type=int, default=20, help="Used in Iteration-based training")

    ## mmd 参数
    # optimizer related   优化算法
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=5e-4)

    # learning rate scheduler related    学习率
    parser.add_argument('--lr_gamma', type=float, default=0.003)
    parser.add_argument('--lr_decay', type=float, default=0.75)
    parser.add_argument('--lr_scheduler', type=str2bool, default=True)

    # transfer related   迁移损失
    parser.add_argument('--transfer_loss_weight', type=float, default=0.5)
    parser.add_argument('--transfer_loss', type=str, default='mmd')

    # #  lmmd 参数
    #     # optimizer related
    #     parser.add_argument('--lr', type=float, default=0.01)
    #     parser.add_argument('--momentum', type=float, default=0.9)
    #     parser.add_argument('--weight_decay', type=float, default=5e-4)
    #
    #     # learning rate scheduler related
    #     parser.add_argument('--lr_gamma', type=float, default=0.0003)
    #     parser.add_argument('--lr_decay', type=float, default=0.75)
    #     parser.add_argument('--lr_scheduler', type=str2bool, default=True)
    #
    #     # transfer related
    #     parser.add_argument('--transfer_loss_weight', type=float, default=0.5)
    #     parser.add_argument('--transfer_loss', type=str, default='lmmd')

    # # adv参数
    # # optimizer related
    # parser.add_argument('--lr', type=float, default=0.01)
    # parser.add_argument('--momentum', type=float, default=0.9)
    # parser.add_argument('--weight_decay', type=float, default=0.001)
    #
    # # learning rate scheduler related
    # parser.add_argument('--lr_gamma', type=float, default=0.001)
    # parser.add_argument('--lr_decay', type=float, default=0.75)
    # parser.add_argument('--lr_scheduler', type=str2bool, default=True)
    #
    # # transfer related
    # parser.add_argument('--transfer_loss_weight', type=float, default=1)
    # parser.add_argument('--transfer_loss', type=str, default='daan')

    return parser


# 固定随机种子，以保证网络相同输入的输出是固定的
def set_random_seed(seed):
    # seed setting
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True  # type: ignore # 固定卷积算法的实现方式
    torch.backends.cudnn.benchmark = False  # type: ignore # 固定cudnn选择的卷积算法
    # benchmark 设置False，是为了保证不使用选择卷积算法的机制，使用固定的卷积算法。
    # 但是，就算是固定的卷积算法，由于其实现不同，也可能是不可控制的，即相同的值，同一个算法卷积出来有细微差别，deterministic设置True保证使用确定性的卷积算法，
    # 二者配合起来，才能保证卷积操作的一致性


# 制作数据集
def load_data(args):
    # 获取source_loader, target_train_loader, target_test_loader
    # 读取数据
    # source_data包含仿真数据，仿真数据标签
    source_data = get_data.get_source(data_dir=args.data_dir, signal_size=args.signal_size)
    # target_data包含实验数据，实验数据标签
    target_data = get_data.get_target(data_dir=args.data_dir, signal_size=args.signal_size)
    n_class = get_data.classes  # 故障种类数量n_class

    # 数据做成Dataset类
    source_dataset = Signal(source_data)
    target_dataset = Signal(target_data)
    print('源域样本个数:{}'.format(len(source_dataset)))
    print('目标域样本个数:{}'.format(len(target_dataset)))
    print('源域信号长度:{}'.format(source_dataset[3][0].shape))
    print('目标域信号长度:{}'.format(target_dataset[3][0].shape))

    # 划分target训练/测试集（source、target_train、target_test）
    train_test_ratio = args.train_test_ratio
    train_len_target = int(train_test_ratio * len(target_dataset))
    test_len_target = len(target_dataset) - train_len_target

    target_train_dataset, target_test_dataset = random_split(
        dataset=target_dataset,
        lengths=[train_len_target, test_len_target],
        generator=torch.Generator().manual_seed(args.seed)
    )

    target_train_dataset, target_clf_train_dataset = random_split(
        dataset=target_train_dataset,
        lengths=[len(target_train_dataset) - args.target_clf_batch_size, args.target_clf_batch_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    source_train_dataset, source_test_dataset = random_split(
        dataset=source_dataset,
        lengths=[int(train_test_ratio * len(source_dataset)),
                 len(source_dataset) - int(train_test_ratio * len(source_dataset))],
        generator=torch.Generator().manual_seed(args.seed)
    )

    # 使用Dataloader把数据集做成训练用的可迭代对象
    source_train_loader = DataLoader(
        dataset=source_train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False)#源域训练集
    print('source_train_loader大小:{}'.format(len(source_train_loader.sampler))) # type: ignore

    source_test_loader = DataLoader(
        dataset=source_test_dataset,
        batch_size=args.batch_size,
        shuffle=True#源域测试集
    )
    print('source_test_loader大小:{}'.format(len(source_test_loader.sampler))) # type: ignore
    target_train_loader = DataLoader(
        dataset=target_train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False)
    print('target_train_loader大小:{}'.format(len(target_train_loader.sampler))) # type: ignore

    target_test_loader = DataLoader(
        dataset=target_test_dataset,
        batch_size=args.batch_size,
        shuffle=True)
    print('target_test_loader大小:{}'.format(len(target_test_loader.sampler))) # type: ignore
    target_clf_train_loader = DataLoader(
        dataset=target_clf_train_dataset,
        batch_size=args.target_clf_batch_size,
        shuffle=True
    )
    print('target_clf_train_loader大小:{}'.format(len(target_clf_train_loader.sampler))) # type: ignore

    return source_train_loader, source_test_loader, target_train_loader, target_test_loader, target_clf_train_loader, n_class


# 定义网络（域适应损失损失函数、分类损失损失函数）
def get_model(args):
    model = models.TransferNet(
        args.n_class, transfer_loss=args.transfer_loss, max_iter=args.max_iter)
        #args.n_class, max_iter=args.max_iter)
    return model


# 定义优化器
def get_optimizer(model, args):
    initial_lr = args.lr if not args.lr_scheduler else 1.0
    params = model.get_parameters(initial_lr=initial_lr)
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay,
                                nesterov=False)
    return optimizer


# 调整优化器的学习率
def get_scheduler(optimizer, args):
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda x: args.lr * (1. + args.lr_gamma * float(x)) ** (
        -args.lr_decay))
    return scheduler


# 训练
def train(source_train_loader, source_test_loader, target_train_loader, target_test_loader, target_clf_train_loader,
          model, optimizer, lr_scheduler, args):
    len_source_loader = len(source_train_loader)
    len_target_loader = len(target_train_loader)
    print('len(source_loader):{}'.format(len_source_loader))
    print('len(target_loader):{}'.format(len_target_loader))
    n_batch = min(len_source_loader, len_target_loader)
    if n_batch == 0:
        n_batch = args.n_iter_per_epoch

    iter_source, iter_target = iter(source_train_loader), iter(target_train_loader)

    gpttsne(model, source_train_loader,target_train_loader, args, 'Epoch0')

    best_acc = 0
    stop = 0
    log = []
    for e in range(1, args.n_epoch + 1):
        model.train()
        train_loss_clf = utils.AverageMeter()#分类损失
        train_loss_transfer = utils.AverageMeter()#迁移损失
        train_loss_total = utils.AverageMeter()
        train_loss_target_clf = utils.AverageMeter()
        model.epoch_based_processing(n_batch)

        if max(len_target_loader, len_source_loader) != 0:
            iter_source, iter_target = iter(source_train_loader), iter(target_train_loader)

        for _ in range(n_batch):
            data_source, label_source = next(iter_source)  # .next()
            data_target, _ = next(iter_target)  # .next()
            data_source, label_source = data_source.to(
                args.device), label_source.to(args.device)
            data_target = data_target.to(args.device)
            clf_loss, transfer_loss = model(data_source, data_target, label_source)
            #clf_loss= model(data_source, data_target, label_source)
            loss = clf_loss + args.transfer_loss_weight * transfer_loss
            #loss = clf_loss
            loss.sum()
            optimizer.zero_grad()
            loss.backward() # type: ignore
            optimizer.step()
            if lr_scheduler:
                lr_scheduler.step()

            train_loss_clf.update(clf_loss.item())
            train_loss_transfer.update(transfer_loss.item())
            train_loss_total.update(loss.item())

        info = 'Epoch: [{:2d}/{}], cls_loss: {:.4f}, transfer_loss: {:.4f}, total_Loss: {:.4f}, train_loss_target: {:.4f}'.format(
            e, args.n_epoch, train_loss_clf.avg, train_loss_transfer.avg, train_loss_total.avg, # type: ignore
            train_loss_target_clf.avg)
        '''info = 'Epoch: [{:2d}/{}], cls_loss: {:.4f},  total_Loss: {:.4f}, train_loss_target: {:.4f}'.format(
            e, args.n_epoch, train_loss_clf.avg,  train_loss_total.avg, train_loss_target_clf.avg)'''
        stop += 1

        # 源域训练集分类准确率
        train_acc, _, train_pred, train_correct = test(model, source_train_loader, args)
        info += ', train_acc: {:.4f}'.format(train_acc)
        print('训练集预测标签：{}'.format(train_pred))
        print('正确标签：{}'.format(train_correct))

        # 源域测试集分类准确率
        train_val_acc, _, _, _ = test(model, source_test_loader, args)
        info += ', train_val_acc: {:.4f}'.format(train_val_acc)

        # Test
        test_acc, test_loss, test_pred, correct = test(model, target_test_loader, args)
        info += ',\n\t test_loss {:4f}, test_acc: {:.4f}'.format(test_loss, test_acc)
        print('测试集预测标签：{}'.format(test_pred))
        print('正确标签：{}'.format(correct))

        log.append([train_loss_clf.avg, train_loss_transfer.avg, train_loss_total.avg, # type: ignore
                    train_acc, train_val_acc, test_loss, test_acc])
        '''log.append([train_loss_clf.avg, train_loss_total.avg, train_acc, train_val_acc, test_loss, test_acc])'''

        np_log = np.array(log, dtype=float)
        np.savetxt('train_log.csv', np_log, delimiter=',', fmt='%.6f')

        if best_acc < test_acc:
            best_acc = test_acc
            print('save model')
            torch.save(model.state_dict(), 'model.pth')
            stop = 0
        if args.early_stop > 0 and stop >= args.early_stop:
            print(info)
            break
        print(info)

        if e % 100 == 0:
            title = 'Epoch{}'.format(e)
            gpttsne(model, source_train_loader, target_train_loader,
                                               args, title)

    print('Transfer result: {:.4f}'.format(best_acc))


# 测试
def test(model, target_test_loader, args):
    model.eval()
    test_loss = utils.AverageMeter()
    correct = 0
    criterion = torch.nn.CrossEntropyLoss()
    len_target_dataset = len(target_test_loader.dataset)
    print('len_target_test_loader:{}'.format(len_target_dataset))
    with torch.no_grad():
        for data, target in target_test_loader:
            data, target = data.to(args.device), target.to(args.device)
            s_output = model.predict(data)
            loss = criterion(s_output, target)
            test_loss.update(loss.item())
            pred = torch.nn.functional.softmax(s_output, dim=1)
            pred = torch.max(pred, 1)[1]
            correct += torch.sum(pred == target)
    acc = 100. * correct / len_target_dataset
    print(correct)  # 输出预测正确的总数
    return acc.cpu(), test_loss.avg, pred, target # type: ignore


def main():
    parser = get_parser()
    args = parser.parse_args()
    setattr(args, "device", torch.device('mps' if torch.backends.mps.is_available() else 'cpu'))
    print(args)
    set_random_seed(args.seed)

    source_train_loader, source_test_loader, target_train_loader, target_test_loader, target_clf_train_loader, n_class = load_data(
        args)
    #
    # 检查数据集是否正确加载
    source_signal = source_train_loader.dataset[5][0]
    target_signal = target_train_loader.dataset[5][0]
    source_label = source_train_loader.dataset[5][1]
    target_label = target_train_loader.dataset[5][1]
    t = source_signal.shape[1]
    t = range(1, t + 1)
    plt.figure()
    plt.plot(t, source_signal[0, :], label='source{:d}'.format(source_label))
    plt.plot(t, target_signal[0, :], color='red', linewidth=1.0, label='target{:d}'.format(target_label))
    plt.legend(loc='upper right')
    plt.xlabel('t')
    plt.ylabel('A')
    plt.title('signal')
    plt.show()

    print(target_train_loader.dataset)
    setattr(args, "n_class", n_class)

    if args.epoch_based_training:
        setattr(args, "max_iter", args.n_epoch * min(len(source_train_loader), len(target_train_loader)))
    else:
        setattr(args, "max_iter", args.n_epoch * args.n_iter_per_epoch)

    model = get_model(args)
    model.to(args.device)
    optimizer = get_optimizer(model, args)

    if args.lr_scheduler:
        scheduler = get_scheduler(optimizer, args)
    else:
        scheduler = None

    train(source_train_loader, source_test_loader, target_train_loader, target_test_loader, target_clf_train_loader,
          model, optimizer, scheduler, args)

    load_log('train_log.csv')

    show_confusion('model.pth', target_test_loader, args)


if __name__ == "__main__":
    main()
