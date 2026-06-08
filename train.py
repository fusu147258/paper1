import os
import shutil

import config
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from classifier_models import PreActResNet18, ResNet18
from dataloader import get_dataloader
from networks.models import Generator, NetC_MNIST
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from utils import progress_bar
from DWT.DWT import noise_trigger,merge_N_HH,merge_gray_HH,noise_trigger_gray,merge_N_HL,merge_gray_HL
# -------------------------------------------------------------------------------------

def train(opt):
    # Prepare model for the selected dataset
    if opt.dataset == "cifar10":
        netC = PreActResNet18().to(opt.device)
    elif opt.dataset == "gtsrb":
        netC = PreActResNet18(num_classes=43).to(opt.device)
    elif opt.dataset == "mnist":
        netC = NetC_MNIST().to(opt.device)
    else:
        raise Exception("Invalid dataset")

    # Optimizer and scheduler
    optimizerC = torch.optim.SGD(netC.parameters(), opt.lr_C, momentum=0.9, weight_decay=5e-4)
    schedulerC = torch.optim.lr_scheduler.MultiStepLR(optimizerC, opt.schedulerC_milestones, opt.schedulerC_lambda)

    # For tensorboard logging
    log_dir = os.path.join(opt.checkpoints, opt.dataset, opt.mode)
    os.makedirs(log_dir, exist_ok=True)
    log_dir = os.path.join(log_dir, "log_dir")
    os.makedirs(log_dir, exist_ok=True)
    tf_writer = SummaryWriter(log_dir=log_dir)

    # Continue training or start from scratch
    ckpt_folder = os.path.join(opt.checkpoints, opt.dataset, opt.mode)
    ckpt_path = os.path.join(ckpt_folder, "{}_clean_ckpt.pth.tar".format(opt.dataset))
    if os.path.exists(ckpt_path):
        state_dict = torch.load(ckpt_path)
        netC.load_state_dict(state_dict["netC"])
        optimizerC.load_state_dict(state_dict["optimizerC"])
        schedulerC.load_state_dict(state_dict["schedulerC"])
        epoch = state_dict["epoch"] + 1
        best_acc_clean = state_dict["best_acc_clean"]
        print("Continue training from checkpoint")
    else:
        best_acc_clean = 0.0
        epoch = 1
        print("Training from scratch")

    # Prepare dataset
    train_dl = get_dataloader(opt, train=True)  # Training dataset
    test_dl = get_dataloader(opt, train=False)  # Test dataset

    # Training loop
    for i in range(opt.n_iters):
        print(f"Epoch {epoch} - {opt.dataset} | Clean Training:")

        # Training step
        netC.train()
        total_loss, correct, total = 0, 0, 0
        for inputs, targets in train_dl:
            inputs, targets = inputs.to(opt.device), targets.to(opt.device)

            # Forward pass
            outputs = netC(inputs)
            loss = F.cross_entropy(outputs, targets)

            # Backward pass and optimization
            optimizerC.zero_grad()
            loss.backward()
            optimizerC.step()

            # Metrics
            total_loss += loss.item() * targets.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

        avg_loss = total_loss / total
        acc_clean = 100.0 * correct / total
        print(f"Train Loss: {avg_loss:.4f}, Clean Accuracy: {acc_clean:.2f}%")

        # Update scheduler
        schedulerC.step()

        # Evaluation step
        netC.eval()
        total_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for inputs, targets in test_dl:
                inputs, targets = inputs.to(opt.device), targets.to(opt.device)

                outputs = netC(inputs)
                loss = F.cross_entropy(outputs, targets)

                total_loss += loss.item() * targets.size(0)
                _, predicted = outputs.max(1)
                correct += predicted.eq(targets).sum().item()
                total += targets.size(0)

        avg_loss = total_loss / total
        acc_clean = 100.0 * correct / total
        print(f"Test Loss: {avg_loss:.4f}, Clean Accuracy: {acc_clean:.2f}%")

        # Save best model
        if acc_clean > best_acc_clean:
            print("Saving best model...")
            best_acc_clean = acc_clean
            state_dict = {
                "netC": netC.state_dict(),
                "optimizerC": optimizerC.state_dict(),
                "schedulerC": schedulerC.state_dict(),
                "epoch": epoch,
                "best_acc_clean": best_acc_clean,
            }
            os.makedirs(ckpt_folder, exist_ok=True)
            torch.save(state_dict, ckpt_path)

        epoch += 1
        if epoch > opt.n_iters:
            break


def main():
    opt = config.get_arguments().parse_args()
    if opt.dataset == "mnist" or opt.dataset == "cifar10":
        opt.num_classes = 10
    elif opt.dataset == "gtsrb":
        opt.num_classes = 43
    elif opt.dataset == "celeba":
        opt.num_classes = 8
    else:
        raise Exception("Invalid Dataset")

    if opt.dataset == "cifar10":
        opt.input_height = 32
        opt.input_width = 32
        opt.input_channel = 3
    elif opt.dataset == "gtsrb":
        opt.input_height = 32
        opt.input_width = 32
        opt.input_channel = 3
    elif opt.dataset == "mnist":
        opt.input_height = 28
        opt.input_width = 28
        opt.input_channel = 1
    else:
        raise Exception("Invalid Dataset")
    train(opt)


if __name__ == "__main__":
    main()
