import abc

import torch
import torch.nn as nn


class BaseNet(nn.Module, abc.ABC):

    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def feature_extractor(self, x, mask=None):
        pass

    @abc.abstractmethod
    def classifier(self, x):
        pass

    def forward(self, x, mask=None):
        x = self.feature_extractor(x, mask)
        x = self.classifier(x)
        return x
    
class ContrastiveNet(nn.Module, abc.ABC):

    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def feature_extractor(self, x, mask=None):
        pass

    @abc.abstractmethod
    def classifier(self, x):
        pass

    def forward(self, x1, x2, mask1=None, mask2=None):
        x1 = self.feature_extractor(x1, mask1)
        x2 = self.feature_extractor(x2, mask2)
        cosine_similarities = nn.functional.cosine_similarity(x1, x2, dim=-1)  # 可以选择其他差异计算方式
        combined_features = torch.cat((x1, x2, cosine_similarities.unsqueeze(1)), dim=1)
        x = self.classifier(combined_features)
        return x

class MilkmeNet(nn.Module, abc.ABC):

    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def feature_extractor(self, x, mask=None):
        pass

    @abc.abstractmethod
    def classifier(self, x):
        pass

    def forward(self, x1, x2, mask=None):
        x = self.feature_extractor(x1, x2, mask)
        x = self.classifier(x)
        return x
    
class MilkmeNet2(nn.Module, abc.ABC):

    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def feature_extractor(self, x, mask=None):
        pass

    @abc.abstractmethod
    def classifier(self, x):
        pass

    def forward(self, x1, x2, mask=None):
        x = self.feature_extractor(x1, mask)
        x = self.classifier(x, x2)
        return x

class TMeanNet(BaseNet):

    def __init__(self, last_dim=161, hidden_sizes=[256, 128], dropout=0.5):
        super().__init__()
        self.fcs = nn.Sequential()
        last_dim = last_dim
        for h in hidden_sizes:
            self.fcs.append(nn.Linear(last_dim, h))
            self.fcs.append(nn.ReLU())
            self.fcs.append(nn.Dropout(dropout))
            last_dim = h
        self.output = nn.Linear(last_dim, 1)

    def feature_extractor(self, x, mask=None):
        return x.mean(dim=1)

    def classifier(self, x):
        return self.output(self.fcs(x))
