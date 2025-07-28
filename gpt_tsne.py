import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch
import os
import matplotlib
matplotlib.rc("font", family='Microsoft YaHei')
matplotlib.rcParams['font.size'] = 20


# 使用特征提取器提取源域和目标域数据的特征
def extract_features(dataloader, model, args):
    features = []
    labels = []
    for inputs, targets in dataloader:
        inputs = inputs.to(args.device)
        with torch.no_grad():
            output = model.feature_extractor(inputs)
        features.append(output.cpu().numpy())
        labels.append(targets.numpy())
    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    return features, labels


def gpttsne(model, source_test_dataloader,
                         target_test_dataloader, args, title):

    # Setup the network
    model.eval()

    source_features, source_labels = extract_features(source_test_dataloader, model, args)
    target_features, target_labels = extract_features(target_test_dataloader, model, args)

    # 5. 使用t-SNE降维
    tsne = TSNE(n_components=2, perplexity=50, early_exaggeration=20, learning_rate=200, n_iter=300, init='pca', random_state=42)
    combined_features = np.concatenate([source_features, target_features], axis=0)
    combined_labels = np.concatenate([source_labels, target_labels + len(np.unique(source_labels))], axis=0)
    reduced_features = tsne.fit_transform(combined_features)

    # 6. 可视化降维后的数据
    plt.figure(figsize=(10, 10),dpi=300)

    num_classes = len(np.unique(source_labels))
    colors = plt.cm.get_cmap("tab10", num_classes)
    class_names = ["IR1", "IR2", "OR1", "OR2"]

    # 绘制源域数据点
    for i in range(num_classes):
        plt.scatter(reduced_features[combined_labels == i, 0], reduced_features[combined_labels == i, 1], marker='o',
                    color=colors(i), label=f"source {class_names[i]}")

    # 绘制目标域数据点
    for i in range(num_classes, num_classes * 2):
        plt.scatter(reduced_features[combined_labels == i, 0], reduced_features[combined_labels == i, 1], marker='x',
                    color=colors(i - num_classes), label=f"target {class_names[i - num_classes]}")
    plt.legend()
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")

    imgName = title
    folder = os.path.abspath('./images')

    if not os.path.exists(folder):
        os.makedirs(folder)

    # Check extension in case.
    if not (imgName.endswith('.jpg') or imgName.endswith('.png') or imgName.endswith('.jpeg')):
        imgName = os.path.join(folder, imgName + '.png')

    print('Saving ' + imgName + ' ...')
    plt.savefig(imgName, bbox_inches='tight')
    plt.close()
