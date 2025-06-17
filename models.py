import torch
from torch import nn
from transfer_losses import TransferLoss
import math


# ----------------------------inputsize >=28-------------------------------------------------------------------------
class SelfAttention1D(nn.Module):
    def __init__(self, in_channels, attention_size):
        super(SelfAttention1D, self).__init__()

        self.query = nn.Linear(in_channels, attention_size)
        self.key = nn.Linear(in_channels, attention_size)
        self.value = nn.Linear(in_channels, attention_size)

    def forward(self, x):
        q = self.query(x)
        k = self.key(x).transpose(-2, -1)
        v = self.value(x)

        attention_weights = torch.softmax(torch.matmul(q, k) / math.sqrt(x.size(-1)), dim=-1)
        attention_output = torch.matmul(attention_weights, v)
        return attention_output


class TransferNet(nn.Module):
    def __init__(self, num_class=4, transfer_loss='mmd', max_iter=1000, in_channel=1, **kwargs):
        super(TransferNet, self).__init__()

        self.num_class = num_class
        out_channel = self.num_class

        self.transfer_loss = transfer_loss
        transfer_loss_args = {
            "loss_type": self.transfer_loss,
            "max_iter": max_iter,
            "num_class": num_class
        }
        self.adapt_loss = TransferLoss(**transfer_loss_args)
        self.criterion = torch.nn.CrossEntropyLoss()

        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channel, 16, kernel_size=8),  # 16, 26 ,26
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True)
            )
        # nn.MaxPool1d(kernel_size=2, stride=2)

        self.layer2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3),  # 32, 24, 24
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2))  # 32, 12,12     (24-2) /2 +1

        self.layer3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3),  # 64, 502
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool1d(4))  # 64, 4

        self.layer4 = nn.Sequential(
            nn.Linear(64 * 4, 32),
            nn.ReLU(inplace=True)
        )

        self.self_attention = SelfAttention1D(64, 64)

        self.classifier_layer = nn.Sequential(
            nn.Linear(32, out_channel))

    def feature_extractor(self, x):
        x = self.layer1(x)
        # print(x.size())
        x = self.layer2(x)
        # print(x.size())
        x = self.layer3(x)
        # print(x.size())
        x = x.permute(0, 2, 1)  # Change the dimensions to (batch_size, sequence_length, channels)
        x = self.self_attention(x)
        x = x.permute(0, 2, 1)  # Change the dimensions back to (batch_size, channels, sequence_length)
        x = x.reshape(x.size(0), -1)
        x = self.layer4(x)
        return x

    def forward(self, source, target, source_label):
        source = self.feature_extractor(source)
        target = self.feature_extractor(target)
        # classification
        source_clf = self.classifier_layer(source)
        clf_loss = self.criterion(source_clf, source_label)#预测类别到标签之间的分类损失
        # transfer
        kwargs = {}
        if self.transfer_loss == "lmmd":
            kwargs['source_label'] = source_label
            target_clf = self.classifier_layer(target)
            kwargs['target_logits'] = torch.nn.functional.softmax(target_clf, dim=1)
        elif self.transfer_loss == "daan":
            source_clf = self.classifier_layer(source)
            kwargs['source_logits'] = torch.nn.functional.softmax(source_clf, dim=1)
            target_clf = self.classifier_layer(target)
            kwargs['target_logits'] = torch.nn.functional.softmax(target_clf, dim=1)
        elif self.transfer_loss == 'bnm':
            tar_clf = self.classifier_layer(target)
            target = nn.Softmax(dim=1)(tar_clf)

        transfer_loss = self.adapt_loss(source, target, **kwargs)
        return clf_loss , transfer_loss 

    def get_parameters(self, initial_lr=1.0):
        params = [
            {'params': self.layer1.parameters(), 'lr': 0.1 * initial_lr},
            {'params': self.layer2.parameters(), 'lr': 0.1 * initial_lr},
            {'params': self.layer3.parameters(), 'lr': 0.1 * initial_lr},
            {'params': self.layer4.parameters(), 'lr': 0.1 * initial_lr},
            {'params':self.self_attention.parameters(), 'lr': 0.1 * initial_lr},
            {'params': self.classifier_layer.parameters(), 'lr': 1.0 * initial_lr},
        ]
        # Loss-dependent
        if self.transfer_loss == "adv":
            params.append(
                {'params': self.adapt_loss.loss_func.domain_classifier.parameters(), 'lr': 1.0 * initial_lr} # type: ignore
            )
        elif self.transfer_loss == "daan":
            params.append(
                {'params': self.adapt_loss.loss_func.domain_classifier.parameters(), 'lr': 1.0 * initial_lr} # type: ignore
            )
            params.append(
                {'params': self.adapt_loss.loss_func.local_classifiers.parameters(), 'lr': 1.0 * initial_lr} # type: ignore
            )
        return params

    def predict(self, x):
        x = self.feature_extractor(x)
        clf = self.classifier_layer(x)
        return clf

    def epoch_based_processing(self, *args, **kwargs):
        if self.transfer_loss == "daan":
            self.adapt_loss.loss_func.update_dynamic_factor(*args, **kwargs) # type: ignore
        else:
            pass
        



class LstmTransferNet(nn.Module):
    def __init__(self, num_class=4, transfer_loss='mmd', max_iter=1000, in_channel=1, **kwargs):
        super(LstmTransferNet, self).__init__()

        self.num_class = num_class
        out_channel = self.num_class

        self.transfer_loss = transfer_loss
        transfer_loss_args = {
            "loss_type": self.transfer_loss,
            "max_iter": max_iter,
            "num_class": num_class
        }
        self.adapt_loss = TransferLoss(**transfer_loss_args)
        self.criterion = torch.nn.CrossEntropyLoss()

        self.layer0 = nn.LSTM(
            input_size=in_channel,
            hidden_size=16,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )
        # nn.MaxPool1d(kernel_size=2, stride=2)

        self.layer1 = nn.Sequential(
            nn.Conv1d(16, 16, kernel_size=10),  # 16, 26 ,26
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True)
            )
        # nn.MaxPool1d(kernel_size=2, stride=2)

        self.layer2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3),  # 32, 24, 24
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2))  # 32, 12,12     (24-2) /2 +1

        self.layer3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3),  # 64, 502
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool1d(4))  # 64, 4

        self.layer4 = nn.Sequential(
            nn.Linear(64 * 4, 32),
            nn.ReLU(inplace=True)
        )

        self.self_attention = SelfAttention1D(64, 64)

        self.classifier_layer = nn.Sequential(
            nn.Linear(32, out_channel))

    def feature_extractor(self, x):
            # x: (batch, 1, 4000) -> (batch, 4000, 1)
            x = x.permute(0, 2, 1)
            x, _ = self.layer0(x)  # LSTM expects (batch, seq_len, input_size)
            x = x.permute(0, 2, 1)  # (batch, hidden, seq_len) for Conv1d
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = x.permute(0, 2, 1)
            x = self.self_attention(x)
            x = x.permute(0, 2, 1)
            x = x.reshape(x.size(0), -1)
            x = self.layer4(x)
            return x

    def forward(self, source, target, source_label):
        source = self.feature_extractor(source)
        target = self.feature_extractor(target)
        # classification
        source_clf = self.classifier_layer(source)
        clf_loss = self.criterion(source_clf, source_label)#预测类别到标签之间的分类损失
        # transfer
        kwargs = {}
        if self.transfer_loss == "lmmd":
            kwargs['source_label'] = source_label
            target_clf = self.classifier_layer(target)
            kwargs['target_logits'] = torch.nn.functional.softmax(target_clf, dim=1)
        elif self.transfer_loss == "daan":
            source_clf = self.classifier_layer(source)
            kwargs['source_logits'] = torch.nn.functional.softmax(source_clf, dim=1)
            target_clf = self.classifier_layer(target)
            kwargs['target_logits'] = torch.nn.functional.softmax(target_clf, dim=1)
        elif self.transfer_loss == 'bnm':
            tar_clf = self.classifier_layer(target)
            target = nn.Softmax(dim=1)(tar_clf)

        transfer_loss = self.adapt_loss(source, target, **kwargs)
        return clf_loss , transfer_loss 

    def get_parameters(self, initial_lr=1.0):
        params = [
            {'params': self.layer1.parameters(), 'lr': 0.1 * initial_lr},
            {'params': self.layer2.parameters(), 'lr': 0.1 * initial_lr},
            {'params': self.layer3.parameters(), 'lr': 0.1 * initial_lr},
            {'params': self.layer4.parameters(), 'lr': 0.1 * initial_lr},
            {'params':self.self_attention.parameters(), 'lr': 0.1 * initial_lr},
            {'params': self.classifier_layer.parameters(), 'lr': 1.0 * initial_lr},
        ]
        # Loss-dependent
        if self.transfer_loss == "adv":
            params.append(
                {'params': self.adapt_loss.loss_func.domain_classifier.parameters(), 'lr': 1.0 * initial_lr} # type: ignore
            )
        elif self.transfer_loss == "daan":
            params.append(
                {'params': self.adapt_loss.loss_func.domain_classifier.parameters(), 'lr': 1.0 * initial_lr} # type: ignore
            )
            params.append(
                {'params': self.adapt_loss.loss_func.local_classifiers.parameters(), 'lr': 1.0 * initial_lr} # type: ignore
            )
        return params

    def predict(self, x):
        x = self.feature_extractor(x)
        clf = self.classifier_layer(x)
        return clf

    def epoch_based_processing(self, *args, **kwargs):
        if self.transfer_loss == "daan":
            self.adapt_loss.loss_func.update_dynamic_factor(*args, **kwargs) # type: ignore
        else:
            pass