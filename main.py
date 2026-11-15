# Setup so we have a basis for any libaries we need and the version we would be using
import os
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lrs
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
import matplotlib.pyplot as plt
import seaborn as sb
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score


print("Python3.12 is working as expected")
