import numpy as np
import cv2
import time
import os
import pandas as pd
from tqdm import tqdm
from collections import deque
from random import shuffle
import torch
from torchvision import models
from torch.utils.data import random_split
import copy

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

folder_name = 'datanew'

FILE_I_END = len(os.listdir(f'./{folder_name}/'))

WIDTH = 232
HEIGHT = 232
LR = 1e-3
EPOCHS = 5

MODEL_NAME = 'FullModel.h5'
PREV_MODEL = 'FullModel.h5'

LOAD_MODEL = True

weights = models.ResNeXt101_64X4D_Weights.IMAGENET1K_V1
model = models.resnext101_64x4d(weights=weights)
model.fc = torch.nn.Linear(model.fc.in_features, 6)
model.to(device)

if LOAD_MODEL:
    model.load_state_dict(torch.load(PREV_MODEL))
    print('We have loaded a previous model!!!!')


def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()

    # best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()   # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data.
            data_order = [i for i in range(1,FILE_I_END+1)]
            shuffle(data_order)
            generator1 = torch.Generator().manual_seed(42)
            data_map = {}
            data_map['train'], data_map['val'] = random_split(data_order, [0.9, 0.1], generator=generator1)
            for i in tqdm(data_map[phase]):
                try:
                    file_name = f'./{folder_name}/training_data-{i}.npy'
                    data = np.load(file_name, allow_pickle=True)
                except Exception as ex:
                    print(str(ex))
                    continue
                max_elements = 10
                for n in tqdm(range(0,501-max_elements,max_elements), leave=False):
                    data_in = data[n:n+max_elements,0]
                    data_in = np.concatenate(data_in, axis=0)
                    data_in = data_in.reshape([max_elements,HEIGHT,WIDTH,3]).astype('float64')
                    data_out = data[n:n+max_elements,1]
                    data_out = np.concatenate(data_out, axis=0)
                    data_out = data_out.reshape([max_elements,6])
                    # print(data_in.shape)
                    # print(data_out.shape)
                    inputs = torch.tensor(data_in).to(device, dtype=torch.float)
                    inputs = inputs.permute(0, 3, 1, 2)
                    labels = torch.argmax(torch.tensor(data_out).to(device, dtype=torch.float), dim=1)

                    # zero the parameter gradients
                    optimizer.zero_grad()

                    # forward
                    # track history if only in train
                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                        # backward + optimize only if in training phase
                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    # statistics
                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)
            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / len(data_map[phase]) * 500
            epoch_acc = running_corrects.double() / len(data_map[phase]) * 500

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # deep copy the model
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                # best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), MODEL_NAME)

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    # load best model weights
    # model.load_state_dict(best_model_wts)
    return model

criterion = torch.nn.CrossEntropyLoss()

# Observe that all parameters are being optimized
optimizer_ft = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

# Decay LR by a factor of 0.1 every 7 epochs
exp_lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)

model = train_model(model, criterion, optimizer_ft, exp_lr_scheduler, EPOCHS)