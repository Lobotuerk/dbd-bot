import numpy as np
from grabscreen import grab_screen
import cv2
import time
from pynput.keyboard import Key, Controller as keycontroller
from pynput.mouse import Button, Controller as mousecontroller
from getkeys import key_check
from collections import deque, Counter
import numpy as np
import win32api
import win32con
import matplotlib.pyplot as plt
import pyautogui
from torchvision import models
import torch

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

keyboard = keycontroller()
mouse = mousecontroller()
GAME_WIDTH = 1920
# GAME_WIDTH = 1440
GAME_HEIGHT = 1080
# GAME_HEIGHT = 900

LR = 1e-3
WIDTH = 960
HEIGHT = 540
MODEL_NAME = 'FullModel.h5'

PREV_MODEL = 'FullModel.h5'

LOAD_MODEL = True

weights = models.ResNeXt101_64X4D_Weights.IMAGENET1K_V1
model = models.resnext101_64x4d(weights=weights)
model.fc = torch.nn.Linear(model.fc.in_features, 6)
model.to(device)
model.eval()

if LOAD_MODEL:
    model.load_state_dict(torch.load(PREV_MODEL))
    print('We have loaded a previous model!!!!')

# space_t = cv2.imread('./templates/space.png')
# ctrl_t = cv2.imread('./templates/ctrl.png')

def wrout():
    keyboard.press('w')

def ctrlrout():
    keyboard.release('w')
    keyboard.press(Key.ctrl)
    time.sleep(3)
    keyboard.release(Key.ctrl)

def spacerout():
    keyboard.release('w')
    keyboard.press(Key.space)
    time.sleep(3)
    keyboard.release(Key.space)

def m1rout():
    keyboard.release('w')
    mouse.press(Button.left)
    time.sleep(1.5)
    mouse.release(Button.left)

def wctrlrout():
    keyboard.press('w')
    keyboard.press(Key.ctrl)
    time.sleep(3)
    keyboard.press('w')
    keyboard.release(Key.ctrl)

def wm1rout():
    keyboard.press('w')
    mouse.press(Button.left)
    time.sleep(0.25)
    keyboard.press('w')
    mouse.release(Button.left)

def wizqrout():
    keyboard.press('w')
    for i in range(25):
        win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, -10, 0)
        time.sleep(0.01)
        keyboard.press('w')

def wderrout():
    keyboard.press('w')
    for i in range(25):
        win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, 10, 0)
        time.sleep(0.01)
        keyboard.press('w')

def main():
    paused = False
    mode_choice = 0
    weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    last_time = time.time()
    with torch.no_grad():
        while(True):

            if not paused:
                screen = grab_screen(region=(0,0,GAME_WIDTH,GAME_HEIGHT))
                screen = cv2.cvtColor(screen, cv2.COLOR_BGR2RGB)
                # cv2.imshow('window',cv2.resize(screen,(960,540)))
                # if cv2.waitKey(25) & 0xFF == ord('q'):
                #     cv2.destroyAllWindows()
                #     break
                # print(screen[1004,1665])
                print("1  ",screen[1006,1721])
                print("2  ",screen[1006,1758])
                print("3  ",screen[1011,1781])
                if np.allclose(screen[1004,1665],[106,106,106]):
                    print("Unready")
                    continue
                elif (np.allclose(screen[1006,1707],[20,18,12])
                and np.allclose(screen[1006,1728],[27,23,16])
                and np.allclose(screen[1011,1751],[27,23,16])):
                    print("Ready")
                    pyautogui.moveTo(1728, 950)
                    time.sleep(1)
                    win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, 10, 0)
                    time.sleep(1)
                    pyautogui.click()
                    time.sleep(1)
                    pyautogui.moveTo(800, 500)
                    continue
                elif (np.allclose(screen[1006,1728],[35,34,25])
                and np.allclose(screen[1011,1751],[30,27,20])):
                    print("Searching")
                    time.sleep(5)
                    continue
                elif (np.allclose(screen[1006,1721],[153,153,153])
                and np.allclose(screen[1005,1758],[152,152,152])
                and np.allclose(screen[1002,1781],[152,152,152])):
                    print("Continue")
                    pyautogui.moveTo(1728, 1006)
                    time.sleep(1)
                    win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, 10, 0)
                    time.sleep(1)
                    pyautogui.click()
                    time.sleep(1)
                    pyautogui.moveTo(800, 500)
                    continue
                last_time = time.time()
                screen = cv2.resize(screen, (WIDTH,HEIGHT))
                data_in = screen.reshape([1,540,960,3]).astype('float64')
                inputs = torch.tensor(data_in).to(device, dtype=torch.float)
                inputs = inputs.permute(0, 3, 1, 2)
                prediction = model(inputs).cpu().numpy()
                weights += np.array([0.1, 0.05, 0.05, 0.05, 0.1, 0.1])
                prediction = np.array(prediction) * weights
                mode_choice = np.argmax(prediction)
                # print('loop took {} seconds'.format(time.time()-last_time))
                last_time = time.time()
                # print(prediction)

                if mode_choice == 0:
                    wrout()
                    choice_picked = 'w'
                    weights[mode_choice] *= 0.8
                elif mode_choice == 1:
                    spacerout()
                    choice_picked = 'space'
                    weights[mode_choice] *= 0
                elif mode_choice == 2:
                    wctrlrout()
                    choice_picked = 'w+ctrl'
                    weights[mode_choice] *= 0
                elif mode_choice == 3:
                    wm1rout()
                    choice_picked = 'w+m1'
                    weights[mode_choice] *= 0.2
                elif mode_choice == 4:
                    wizqrout()
                    choice_picked = 'w+izq'
                    weights[mode_choice] *= 0.8
                elif mode_choice == 5:
                    wderrout()
                    choice_picked = 'w+der'
                    weights[mode_choice] *= 0.8

                print('loop took {} seconds. Choice: {}'.format( round(time.time()-last_time, 3) , choice_picked))
                # print(weights)
            keys = key_check()

            if 84 in keys[0]:
                if paused:
                    print("UNPAUSED")
                    paused = False
                    time.sleep(1)
                else:
                    print("PAUSED")
                    paused = True
                    mouse.release(Button.left)
                    keyboard.release(Key.ctrl)
                    keyboard.release(Key.space)
                    keyboard.release('W')
                    time.sleep(1)

main()
