import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import itertools
import models
import matplotlib
matplotlib.rc("font", family='Microsoft YaHei')


def show_confusion(model_file, data_loader, args):
    # 设置类别名称
    class_names = ['IR1', 'IR2', 'OR1', 'OR2']

    # 创建模型实例
    trained_model = models.TransferNet()  # 请根据您的模型进行调整
    trained_model.to(args.device)

    # 加载模型参数
    trained_model.load_state_dict(torch.load(model_file))

    # 将模型设置为评估模式
    trained_model.eval()

    all_preds = []
    all_labels = []

    criterion = torch.nn.CrossEntropyLoss()

    # 在不计算梯度的情况下进行预测
    with torch.no_grad():
        for data, labels in data_loader:
            # 将数据和标签移动到计算设备上
            data, labels = data.to(args.device), labels.to((args.device))

            # 计算预测
            outputs = trained_model.predict(data)
            preds = torch.nn.functional.softmax(outputs, dim=1)

            _, preds = torch.max(preds, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    # 绘制混淆矩阵
    def plot_confusion_matrix(cm, classes, normalize=False, cmap=plt.cm.Blues): # type: ignore
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        fig, ax = plt.subplots(figsize=[8, 6], dpi=300)  # 将图像长宽比设为8：6
        matplotlib.rcParams.update({'font.size': 16})
        plt.imshow(cm, interpolation='nearest', cmap=cmap)
        # plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, fontsize=16)
        plt.yticks(tick_marks, classes, fontsize=16)

        fmt = '.2f' if normalize else 'd'
        thresh = cm.max() / 2.
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(j, i, format(cm[i, j], fmt), horizontalalignment="center", color="white" if cm[i, j] > thresh else "black")

        plt.subplots_adjust(bottom=0.8)
        plt.tight_layout()
        plt.ylabel('actual', fontsize=22)
        plt.xlabel('predicted', fontsize=22)

    # 绘制混淆矩阵
    plot_confusion_matrix(cm, class_names, normalize=True)
    plt.savefig("confusion_matrix.png", format="png", bbox_inches='tight')
    plt.show()

