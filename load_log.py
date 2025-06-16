import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rc("font", family='Microsoft YaHei')
matplotlib.rcParams['font.size'] = 16


# 可视化处理
def load_log(csv_name):
    col_names = ['clf_loss', 'transfer_loss', 'total_loss', 'train_loss', 'train_val_loss', 'test_loss', 'test_acc']
    loss = pd.read_csv(csv_name, names=col_names, header=None)
    loss_np = np.array(loss)
    epoch = range(1, loss_np.shape[0]+1)

    mean_acc = np.mean(loss_np[150:199, 6])
    print('迁移分类准确度为{}'.format(mean_acc))

    # 分类损失
    # 创建图形并设置大小
    fig1, ax1 = plt.subplots(figsize=(8, 6), dpi=300)
    ax1.plot(epoch, loss_np[:, 0], color='navy', linewidth=2, label='训练曲线')
    ax1.plot(epoch, loss_np[:, 5], color='firebrick', linewidth=2, label='测试曲线')
    ax1.legend(loc='upper right')
    ax1.set_xlabel('迭代周期')
    ax1.set_ylabel('损失值')
    # 添加网格线
    ax1.grid(True, linestyle='--', linewidth=0.5)
    # plt.title('分类损失')
    plt.savefig("分类损失.png", format="png", bbox_inches='tight')

    # 分类准确率
    # 创建图形并设置大小
    fig2, ax2 = plt.subplots(figsize=(8, 6), dpi=300)
    ax2.plot(epoch, loss_np[:, 3], color='blue', linewidth=2.0, label='训练曲线')
    ax2.plot(epoch, loss_np[:, 6], color='red', linewidth=2.0, label='测试曲线')

    ax2.legend(loc='lower right')
    ax2.set_xlabel('迭代周期')
    ax2.set_ylabel('准确率')
    # 添加网格线
    ax2.grid(True, linestyle='--', linewidth=0.5)
    # plt.title('Test')
    plt.savefig("分类准确率.png", format="png", bbox_inches='tight')

    # 总损失值
    # 创建图形并设置大小
    fig3, ax3 = plt.subplots(figsize=(8, 6), dpi=300)
    ax3.plot(epoch, loss_np[:, 2], color='purple', linewidth=2, label='训练曲线')
    ax3.legend(loc='upper right')
    ax3.set_xlabel('迭代周期')
    ax3.set_ylabel('损失值')
    # 添加网格线
    ax3.grid(True, linestyle='--', linewidth=0.5)
    plt.savefig("总损失.png", format="png", bbox_inches='tight')

    # 迁移损失值
    # 创建图形并设置大小
    fig4, ax4 = plt.subplots(figsize=(8, 6), dpi=300)
    ax4.plot(epoch, loss_np[:, 1], color='darkorange', linewidth=2, label='训练曲线')
    ax4.legend(loc='upper right')
    ax4.set_xlabel('迭代周期')
    ax4.set_ylabel('损失值')
    # 添加网格线
    ax4.grid(True, linestyle='--', linewidth=0.5)
    plt.savefig("迁移损失.png", format="png", bbox_inches='tight')

    plt.show()


if __name__ == "__main__":
    load_log('train_log.csv')

