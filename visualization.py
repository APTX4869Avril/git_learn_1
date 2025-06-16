import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch
import numpy as np
import os


def visualizePerformance(model, source_test_dataloader,
                         target_test_dataloader, args, title, num_of_samples=100):
    """
    Evaluate the performance of dann and source only by visualization.

    :param model: network
    :param source_test_dataloader: test dataloader of source domain
    :param target_test_dataloader: test dataloader of target domain
    :param args: args
    :param title: title
    :param num_of_samples: the number of samples (from train and test respectively) for t-sne
    :return:
    """

    # Setup the network
    model.eval()

    # Randomly select samples from source domain and target domain.
    if num_of_samples is None:
        num_of_samples = args.batch_size
    else:
        assert len(source_test_dataloader) * num_of_samples, \
            'The number of samples can not bigger than dataset.' # NOT PRECISELY COMPUTATION

    # Collect source data.
    s_images, s_labels, s_tags = [], [], []
    for batch in source_test_dataloader:
        images, labels = batch

        if torch.backends.mps.is_available():
            s_images.append(images.cuda())
        else:
            s_images.append(images)
        s_labels.append(labels)

        s_tags.append(torch.zeros((labels.size()[0])).type(torch.LongTensor)) # type: ignore

        if len(s_images * args.batch_size) > num_of_samples:
            break

    s_images, s_labels, s_tags = torch.cat(s_images)[:num_of_samples], \
                                 torch.cat(s_labels)[:num_of_samples], torch.cat(s_tags)[:num_of_samples]

    # Collect test data.
    t_images, t_labels, t_tags = [], [], []
    for batch in target_test_dataloader:
        images, labels = batch

        if torch.cuda.is_available():
            t_images.append(images.cuda())
        else:
            t_images.append(images)
        t_labels.append(labels)

        t_tags.append(torch.ones((labels.size()[0])).type(torch.LongTensor)) # type: ignore

        if len(t_images * args.batch_size) > num_of_samples:
            break

    t_images, t_labels, t_tags = torch.cat(t_images)[:num_of_samples], \
                                 torch.cat(t_labels)[:num_of_samples], torch.cat(t_tags)[:num_of_samples]

    # Compute the embedding of target domain.
    embedding1 = model.feature_extractor(s_images)
    embedding2 = model.feature_extractor(t_images)

    tsne = TSNE(perplexity=30, n_components=2, init='pca', n_iter=300)

    if torch.backends.mps.is_available():
        dann_tsne = tsne.fit_transform(np.concatenate((embedding1.cpu().detach().numpy(),
                                                       embedding2.cpu().detach().numpy())))
    else:
        dann_tsne = tsne.fit_transform(np.concatenate((embedding1.detach().numpy(),
                                                   embedding2.detach().numpy())))

    plot_embedding(dann_tsne, np.concatenate((s_labels, t_labels)),
                         np.concatenate((s_tags, t_tags)), title)


def plot_embedding(X, y, d, title=None):
    """
    Plot an embedding X with the class label y colored by the domain d.

    :param X: embedding
    :param y: label
    :param d: domain
    :param title: title on the figure

    :return:
    """

    # normalization
    x_min, x_max = np.min(X, 0), np.max(X, 0)
    X = (X - x_min) / (x_max - x_min)

    # Plot colors numbers
    plt.figure(figsize=(10,10))
    ax = plt.subplot(111)

    for i in range(X.shape[0]):
        # plot colored number
        plt.text(X[i, 0], X[i, 1], str(y[i]),
                 color=plt.get_cmap('bwr')(d[i] / 1.),  # 源域是蓝色，目标域是红色
                 fontdict={'weight': 'bold', 'size': 9})

    plt.xticks([])
    plt.yticks([])

    # If title is not given, we assign training_mode to the title.
    if title is not None:
        plt.title(title)

    # Check if folder exist, otherwise need to create it.
    folder = os.path.abspath('./images')

    if not os.path.exists(folder):
        os.makedirs(folder)

    imgName = title

    # Ensure imgName is a string and not None
    if imgName is None:
        imgName = "image"
    imgName = str(imgName)

    # Check extension in case.
    if not (imgName.endswith('.jpg') or imgName.endswith('.png') or imgName.endswith('.jpeg')):
        imgName = os.path.join(folder, imgName + '.jpg')

    print('Saving '+imgName + ' ...')
    plt.savefig(imgName)
    plt.close()