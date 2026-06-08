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
from DWT.DWT import noise_trigger,merge_N_HH,merge_gray_HH,noise_trigger_gray,merge_N_HL,merge_gray_HL,merge_N_LL,merge_N_LH
from sklearn.cluster import KMeans
def create_targets_bd(targets, opt):
    if opt.attack_mode == "all2one":
        bd_targets = torch.ones_like(targets) * opt.target_label
    elif opt.attack_mode == "all2all_mask":
        bd_targets = torch.tensor([(label + 1) % opt.num_classes for label in targets])
    else:
        raise Exception("{} attack mode is not implemented".format(opt.attack_mode))
    return bd_targets.to(opt.device)


# def create_bd(inputs, targets, netG, netM, opt):
#     bd_targets = create_targets_bd(targets, opt)
#     patterns = netG(inputs)
#     patterns = netG.normalize_pattern(patterns)
#
#     masks_output = netM.threshold(netM(inputs))
#     bd_inputs = inputs + (patterns - inputs) * masks_output
#     return bd_inputs, bd_targets, patterns, masks_output
#
#
# def create_cross(inputs1, inputs2, netG, netM, opt):
#     patterns2 = netG(inputs2)
#     patterns2 = netG.normalize_pattern(patterns2)
#     masks_output = netM.threshold(netM(inputs2))
#     inputs_cross = inputs1 + (patterns2 - inputs1) * masks_output
#     return inputs_cross, patterns2, masks_output

# def create_bd(inputs, targets, netG, netM, opt):
#
#     bd_targets = create_targets_bd(targets, opt)
#     pattern_imgs = netG(inputs)
#     patterns_final = [None] * len(inputs)
#     trigger = [None] * len(inputs)
#     masks_output = netM.threshold(netM(inputs))
#
#
#     if opt.dataset == "mnist":
#         for i in range(len(inputs)):
#             patterns_final[i], trigger[i] = merge_gray_HH(inputs[i].unsqueeze(0), pattern_imgs[i].unsqueeze(0))
#             patterns_final[i] = patterns_final[i].to(opt.device)
#             trigger[i] = trigger[i].to(opt.device)
#     else:
#         for i in range(len(inputs)):
#             # patterns_final[i],trigger = merge_N_HH(inputs[i].unsqueeze(0), pattern_imgs[i].unsqueeze(0)).to(opt.device)
#             patterns_final[i], trigger[i] = merge_N_HH(inputs[i].unsqueeze(0), pattern_imgs[i].unsqueeze(0))
#             patterns_final[i] = patterns_final[i].to(opt.device)
#             trigger[i] = trigger[i].to(opt.device)
#
#
#     # 将 patterns_final 转换为 Tensor 列表
#     patterns_final = torch.stack(patterns_final).squeeze(1)
#     trigger = torch.stack(trigger).squeeze(1)
#     pattern_imgs = netG.normalize_pattern(pattern_imgs)
#     patterns_final = netG.normalize_pattern(patterns_final)
#     trigger = netG.normalize_pattern(trigger)
#     bd_inputs = patterns_final
#
#     return bd_inputs, bd_targets,pattern_imgs, trigger, masks_output,inputs
def create_bd(inputs, targets, netG,  opt):
    # 生成后门标签
    bd_targets = create_targets_bd(targets, opt)

    # 生成触发图案，考虑使用批量方式来进行优化
    pattern_imgs = netG(inputs)
    pattern_imgs = netG.normalize_pattern(pattern_imgs)
    # 根据数据集类型选择不同的融合方式
    if opt.dataset == "mnist":
        # 这里将批量输入放入函数中处理
        patterns_final, trigger = merge_gray_HH(inputs, pattern_imgs)
    else:
        patterns_final, trigger = merge_N_HH(inputs, pattern_imgs)

    # 将生成的后门样本、图案和触发器移动到设备上并规范化
    patterns_final = patterns_final.to(opt.device)
    trigger = trigger.to(opt.device)
    # pattern_imgs = netG.normalize_pattern(pattern_imgs)
    # patterns_final = netG.normalize_pattern(patterns_final)
    # trigger = netG.normalize_pattern(trigger)

    # 最终的中毒输入
    bd_inputs = patterns_final

    return bd_inputs, bd_targets, pattern_imgs, trigger, inputs


# def create_cross(inputs1, inputs2, netG, netM, opt):
#
#     pattern2_imgs = netG(inputs2)
#     patterns_final2 = [None] * len(inputs2)
#     trigger2 = [None] * len(inputs2)
#     masks_output = netM.threshold(netM(inputs2))
#     if opt.dataset == "mnist":
#         for i in range(len(inputs2)):
#             patterns_final2[i] = merge_gray_HH(inputs1[i].unsqueeze(0), pattern2_imgs[i].unsqueeze(0)).to(
#             opt.device)
#     else:
#         for i in range(len(inputs2)):
#             # patterns_final2[i],trigger2 = merge_N_HH(inputs1[i].unsqueeze(0), pattern2_imgs[i].unsqueeze(0)).to(
#             # opt.device)
#             patterns_final2[i], trigger2[i] = merge_N_HH(inputs1[i].unsqueeze(0), pattern2_imgs[i].unsqueeze(0))
#             patterns_final2[i] = patterns_final2[i].to(opt.device)
#             trigger2[i] = trigger2[i].to(opt.device)
#
#     patterns_final2 = torch.stack(patterns_final2).squeeze(1)
#     trigger2 = torch.stack(trigger2).squeeze(1)
#     pattern2_imgs = netG.normalize_pattern(pattern2_imgs)
#     patterns_final2 = netG.normalize_pattern(patterns_final2)
#     trigger2 = netG.normalize_pattern(trigger2)
#     inputs_cross = patterns_final2

    # # trigger2 = (patterns_final2 - inputs2) * masks_output
    #
    #
    # # 返回生成的跨样本攻击 inputs_cross、第二组攻击模式 patterns2 和掩码输出 masks_output
    # return inputs_cross, pattern2_imgs, trigger2, masks_output

def creat_patttern(inputs2, netG, netM, opt):
    pattern2_imgs = netG(inputs2)
    pattern2_imgs = netG.normalize_pattern(pattern2_imgs)
    return pattern2_imgs


# def orthogonality_loss(patterns):
#     """
#     计算基于正交性的多样性损失，使生成的模式尽可能正交。
#     patterns: (batch_size, feature_dim) - 生成器的模式输出
#     """
#     # 如果 patterns 是多维张量，将其展平成 (batch_size, feature_dim)
#     if len(patterns.shape) > 2:
#         patterns = patterns.view(patterns.size(0), -1)
#
#     # 计算所有模式向量的点积矩阵 (batch_size, batch_size)
#     dot_product_matrix = torch.matmul(patterns, patterns.T)
#
#     # 创建一个掩码矩阵，去除对角线元素（即自身点积）
#     batch_size = patterns.size(0)
#     mask = torch.ones(batch_size, batch_size, device=patterns.device) - torch.eye(batch_size, device=patterns.device)
#
#     # 计算非对角线元素的绝对值和，作为正交性损失
#     orthogonal_loss = torch.sum(torch.abs(dot_product_matrix * mask)) / (batch_size * (batch_size - 1))
#
#     return orthogonal_loss
#
#
# def train_step(
#         netC, netG, netM, optimizerC, optimizerG, schedulerC, schedulerG, train_dl1, epoch, opt, tf_writer
# ):
#     netC.train()
#     netG.train()
#     print(" Training:")
#     total = 0
#     total_bd = 0
#     total_clean = 0
#
#     total_correct_clean = 0
#     total_bd_correct = 0
#
#     total_loss = 0
#     criterion = nn.CrossEntropyLoss()
#
#     for batch_idx, (inputs1, targets1) in enumerate(train_dl1):
#         optimizerC.zero_grad()
#
#         inputs1, targets1 = inputs1.to(opt.device), targets1.to(opt.device)
#
#         bs = inputs1.shape[0]
#         num_bd = int(opt.p_attack * bs)
#
#         # 生成后门样本
#         inputs_bd, targets_bd, patterns1, trigger1, clean_inputs_filtered = create_bd(inputs1[:num_bd],
#                                                                                       targets1[:num_bd], netG, netM,
#                                                                                       opt)
#         patterns2 = creat_patttern(inputs1[num_bd: num_bd + num_bd], netG, netM, opt)
#
#         # 合并输入
#         total_inputs = torch.cat((inputs_bd, inputs1[num_bd:]), 0)
#         total_targets = torch.cat((targets_bd, targets1[num_bd:]), 0)
#
#         preds = netC(total_inputs)
#         loss_ce = criterion(preds, total_targets)
#
#         # 计算基于正交性的多样性损失
#         patterns_combined = torch.cat((patterns1, patterns2), dim=0)  # 将两个生成的模式组合
#         loss_div = orthogonality_loss(patterns_combined) * opt.lambda_div
#
#         # 总损失
#         total_loss = loss_ce + loss_div
#         total_loss.backward()
#         optimizerC.step()
#         optimizerG.step()
#
#         total += bs
#         total_bd += num_bd
#         total_clean += bs - num_bd
#
#         # 计算准确率
#         total_correct_clean += torch.sum(
#             torch.argmax(preds[num_bd:], dim=1) == total_targets[num_bd:]
#         )
#         total_bd_correct += torch.sum(torch.argmax(preds[:num_bd], dim=1) == targets_bd)
#
#         total_loss_value = loss_ce.detach() * bs
#         avg_loss = total_loss_value / total
#
#         acc_clean = total_correct_clean * 100.0 / total_clean
#         acc_bd = total_bd_correct * 100.0 / total_bd
#
#         infor_string = "CE loss: {:.4f} - Clean Accuracy: {:.3f} | Backdoor Accuracy: {:.3f}".format(
#             avg_loss, acc_clean, acc_bd
#         )
#         infor_string = "CE loss: {:.4f} - Orthogonal Diversity loss: {:.4f} | Clean Accuracy: {:.3f} | Backdoor Accuracy: {:.3f}".format(
#             loss_ce, loss_div, acc_clean, acc_bd
#         )
#         progress_bar(batch_idx, len(train_dl1), infor_string)
#
#         # 仅在最后一个批次保存一些样本
#         if batch_idx == len(train_dl1) - 2:
#             dir_temps = os.path.join(opt.temps, opt.dataset)
#             if not os.path.exists(dir_temps):
#                 os.makedirs(dir_temps)
#
#             # 保存干净样本
#             clean_name = "{}_{}_clean.png".format(opt.dataset, opt.attack_mode)
#             clean_path = os.path.join(dir_temps, clean_name)
#             torchvision.utils.save_image(inputs1[:num_bd], clean_path, normalize=True, pad_value=1)
#
#             # 保存后门样本触发器和中毒样本
#             trigger_name = "{}_{}_trigger.png".format(opt.dataset, opt.attack_mode)
#             trigger_path = os.path.join(dir_temps, trigger_name)
#             poison_name = "{}_{}_poison.png".format(opt.dataset, opt.attack_mode)
#             poison_path = os.path.join(dir_temps, poison_name)
#
#             torchvision.utils.save_image(trigger1, trigger_path, normalize=True, pad_value=1)
#             torchvision.utils.save_image(inputs_bd, poison_path, normalize=True, pad_value=1)
#
#             # 可视化展示干净样本、触发器和中毒样本
#             images = netG.denormalize_pattern(torch.cat((inputs1[:num_bd], patterns1, inputs_bd, trigger1), dim=2))
#             file_name = "{}_{}_images.png".format(opt.dataset, opt.attack_mode)
#             file_path = os.path.join(dir_temps, file_name)
#             torchvision.utils.save_image(images, file_path, normalize=True, pad_value=1)
#
#     if not epoch % 10:
#         # Save figures (tfboard)
#         tf_writer.add_scalars(
#             "Accuracy/lambda_div_{}/".format(opt.lambda_div),
#             {"Clean": acc_clean, "BD": acc_bd},
#             epoch,
#         )
#         tf_writer.add_scalars("Loss/lambda_div_{}".format(opt.lambda_div),
#                               {"CE": loss_ce, "Orthogonal_Diversity": loss_div}, epoch)
#
#     schedulerC.step()
#     schedulerG.step()
#
def train_step(
        netC, netG, netM, optimizerC, optimizerG, schedulerC, schedulerG, train_dl1, epoch, opt, tf_writer
):
    netC.train()
    netG.train()
    print(" Training:")
    total = 0
    total_bd = 0
    total_clean = 0

    total_correct_clean = 0
    total_bd_correct = 0

    total_loss = 0
    criterion = nn.CrossEntropyLoss()
    criterion_div = nn.MSELoss(reduction="none")

    for batch_idx, (inputs1, targets1) in enumerate(train_dl1):
        optimizerC.zero_grad()

        inputs1, targets1 = inputs1.to(opt.device), targets1.to(opt.device)

        bs = inputs1.shape[0]
        num_bd = int(opt.p_attack * bs)

        # 生成后门样本
        inputs_bd, targets_bd, patterns1, trigger1, clean_inputs_filtered = create_bd(inputs1[:num_bd], targets1[:num_bd], netG,
                                                                       opt)
        patterns2 = creat_patttern(inputs1[num_bd: num_bd + num_bd], netG, netM, opt)
        # 合并输入
        total_inputs = torch.cat((inputs_bd, inputs1[num_bd:]), 0)
        total_targets = torch.cat((targets_bd, targets1[num_bd:]), 0)

        preds = netC(total_inputs)
        loss_ce = criterion(preds, total_targets)

        # Calculating diversity loss
        distance_images = criterion_div(inputs1[:num_bd], inputs1[num_bd: num_bd + num_bd])
        distance_images = torch.mean(distance_images, dim=(1, 2, 3))
        distance_images = torch.sqrt(distance_images)

        distance_patterns = criterion_div(patterns1, patterns2)
        # distance_patterns = criterion_div(trigger1, trigger2)
        distance_patterns = torch.mean(distance_patterns, dim=(1, 2, 3))
        distance_patterns = torch.sqrt(distance_patterns)

        loss_div = distance_images / (distance_patterns + opt.EPSILON)
        loss_div = torch.mean(loss_div) * opt.lambda_div

        total_loss = loss_ce + loss_div
        total_loss.backward()
        optimizerC.step()
        optimizerG.step()


        total += bs
        total_bd += num_bd
        total_clean += bs - num_bd

        # 计算准确率
        total_correct_clean += torch.sum(
            torch.argmax(preds[num_bd:], dim=1) == total_targets[num_bd:]
        )
        total_bd_correct += torch.sum(torch.argmax(preds[:num_bd], dim=1) == targets_bd)

        total_loss += loss_ce.detach() * bs
        avg_loss = total_loss / total

        acc_clean = total_correct_clean * 100.0 / total_clean
        acc_bd = total_bd_correct * 100.0 / total_bd

        infor_string = "CE loss: {:.4f} - Clean Accuracy: {:.3f} | Backdoor Accuracy: {:.3f}".format(
            avg_loss, acc_clean, acc_bd
        )
        infor_string = "CE loss: {:.4f} - Diversity loss: {:.4f} | Clean Accuracy: {:.3f} | Backdoor Accuracy: {:.3f}".format(
            loss_ce, loss_div, acc_clean, acc_bd
        )
        progress_bar(batch_idx, len(train_dl1), infor_string)
        if batch_idx == len(train_dl1) - 2:
            dir_temps = os.path.join(opt.temps, opt.dataset,opt.mode)
            if not os.path.exists(dir_temps):
                os.makedirs(dir_temps)

            # 保存干净样本
            clean_name = "{}_{}_clean.png".format(opt.dataset, opt.attack_mode)
            clean_path = os.path.join(dir_temps, clean_name)
            torchvision.utils.save_image(inputs1[:num_bd], clean_path, normalize=True, pad_value=1)

            # 保存后门样本触发器和中毒样本
            trigger_name = "{}_{}_trigger.png".format(opt.dataset, opt.attack_mode)
            trigger_path = os.path.join(dir_temps, trigger_name)
            poison_name = "{}_{}_poison.png".format(opt.dataset, opt.attack_mode)
            poison_path = os.path.join(dir_temps, poison_name)

            torchvision.utils.save_image(trigger1, trigger_path, normalize=True, pad_value=1)
            torchvision.utils.save_image(inputs_bd, poison_path, normalize=True, pad_value=1)

            # 可视化展示干净样本、触发器和中毒样本
            images = netG.denormalize_pattern(torch.cat((inputs1[:num_bd], patterns1, inputs_bd, trigger1), dim=2))
            file_name = "{}_{}_images.png".format(opt.dataset, opt.attack_mode)
            file_path = os.path.join(dir_temps, file_name)
            torchvision.utils.save_image(images, file_path, normalize=True, pad_value=1)

    if not epoch % 10:
        # Save figures (tfboard)
        tf_writer.add_scalars(
            "Accuracy/lambda_div_{}/".format(opt.lambda_div),
            {"Clean": acc_clean, "BD": acc_bd},
            epoch,
        )
        tf_writer.add_scalars("Loss/lambda_div_{}".format(opt.lambda_div), {"CE": loss_ce}, epoch)

    schedulerC.step()
    schedulerG.step()

# # 相似性
# def train_step(
#         netC, netG, netM, optimizerC, optimizerG, schedulerC, schedulerG, train_dl1, epoch, opt, tf_writer
# ):
#     feature_extractor = PreActResNet18().to(opt.device)
#     feature_extractor.eval()  # 将特征提取器设为评估模式
#     netC.train()
#     netG.train()
#     print(" Training:")
#     total = 0
#     total_bd = 0
#     total_clean = 0
#
#     total_correct_clean = 0
#     total_bd_correct = 0
#
#     total_loss = 0
#     criterion = nn.CrossEntropyLoss()
#     criterion_div = nn.MSELoss(reduction="none")
#
#     for batch_idx, (inputs1, targets1) in enumerate(train_dl1):
#         optimizerC.zero_grad()
#         inputs1, targets1 = inputs1.to(opt.device), targets1.to(opt.device)
#         bs = inputs1.shape[0]
#         num_bd = int(opt.p_attack * bs)
#
#         # 生成初步的后门样本和筛选后的干净样本
#         inputs_bd, targets_bd, patterns1, trigger1,  clean_inputs_filtered = create_bd(inputs1[:num_bd], targets1[:num_bd], netG,  opt)
#
#         # 提取清洁样本和中毒样本的特征
#         features_clean = feature_extractor(clean_inputs_filtered)
#         features_bd = feature_extractor(inputs_bd)
#
#         # 计算余弦相似度并排序
#         similarity_scores = torch.nn.functional.cosine_similarity(features_clean, features_bd, dim=1)
#         top_similar_indices = torch.argsort(similarity_scores, descending=True)
#
#         # 根据 opt.p_attack * bs * m 计算采样数量
#         sample_size = int(opt.p_attack * bs * opt.m)
#         selected_indices = top_similar_indices[:sample_size]
#
#         # 使用相似性筛选后的中毒样本集合及其对应的模式和触发器
#         inputs_bd_filtered = inputs_bd[selected_indices]
#         targets_bd_filtered = targets_bd[selected_indices]
#         patterns_filtered = patterns1[selected_indices]
#         trigger_filtered = trigger1[selected_indices]
#         clean_inputs_filtered = clean_inputs_filtered[selected_indices]
#
#         sample_size2 = int(opt.p_attack * bs * opt.m * opt.r)
#
#
#         # 从筛选出的样本集中随机采样 opt.p_attack * bs * m 个样本以保持多样性
#         random_indices = torch.randperm(inputs_bd_filtered.size(0))[:sample_size2]
#         inputs_bd_final = inputs_bd_filtered[random_indices]
#         targets_bd_final = targets_bd_filtered[random_indices]
#         patterns_final = patterns_filtered[random_indices]
#         trigger_final = trigger_filtered[random_indices]
#         clean_inputs_final = clean_inputs_filtered[random_indices]
#
#         # 提取前 5 个样本
#         inputs_bd_to_save = inputs_bd_final[:5]
#         inputs_clean_to_save = clean_inputs_final[:5]
#         patterns_to_save = patterns_final[:5]
#         trigger_to_save = trigger_final[:5]
#
#         # 合并输入和标签
#         total_inputs = torch.cat((inputs_bd_final, inputs1[num_bd:]), 0)
#         total_targets = torch.cat((targets_bd_final, targets1[num_bd:]), 0)
#
#         # 计算预测和损失
#         preds = netC(total_inputs)
#         loss_ce = criterion(preds, total_targets)
#
#         # 计算多样性损失
#         distance_images = criterion_div(inputs1[:num_bd], inputs1[num_bd: num_bd + num_bd])
#         distance_images = torch.mean(distance_images, dim=(1, 2, 3))
#         distance_images = torch.sqrt(distance_images)
#
#         patterns2 = creat_patttern(inputs1[num_bd: num_bd + num_bd], netG, netM, opt)
#         distance_patterns = criterion_div(patterns1, patterns2)
#         distance_patterns = torch.mean(distance_patterns, dim=(1, 2, 3))
#         distance_patterns = torch.sqrt(distance_patterns)
#
#         loss_div = distance_images / (distance_patterns + opt.EPSILON)
#         loss_div = torch.mean(loss_div) * opt.lambda_div
#
#         total_loss = loss_ce + loss_div
#         total_loss.backward()
#         optimizerC.step()
#         optimizerG.step()
#
#         total += bs
#         total_bd += num_bd
#         total_clean += bs - num_bd
#
#         # 计算准确率
#         total_correct_clean += torch.sum(
#             torch.argmax(preds[num_bd:], dim=1) == total_targets[num_bd:]
#         )
#         total_bd_correct += torch.sum(torch.argmax(preds[:num_bd], dim=1) == targets_bd)
#
#         total_loss += loss_ce.detach() * bs
#         avg_loss = total_loss / total
#
#         acc_clean = total_correct_clean * 100.0 / total_clean
#         acc_bd = total_bd_correct * 100.0 / total_bd
#
#         infor_string = "CE loss: {:.4f} - Clean Accuracy: {:.3f} | Backdoor Accuracy: {:.3f}".format(
#             avg_loss, acc_clean, acc_bd
#         )
#         progress_bar(batch_idx, len(train_dl1), infor_string)
#
#         # 可视化保存
#         if batch_idx == len(train_dl1) - 2:
#             dir_temps = os.path.join(opt.temps, opt.dataset,opt.mode)
#             if not os.path.exists(dir_temps):
#                 os.makedirs(dir_temps)
#
#             # 保存前 5 个样本的干净图像、特定模式、中毒图像和触发器
#             clean_name = "{}_{}_filtered_clean_sample.png".format(opt.dataset, opt.attack_mode)
#             clean_path = os.path.join(dir_temps, clean_name)
#             torchvision.utils.save_image(inputs_clean_to_save, clean_path, normalize=True, pad_value=1)
#
#             pattern_name = "{}_{}_filtered_pattern_sample.png".format(opt.dataset, opt.attack_mode)
#             pattern_path = os.path.join(dir_temps, pattern_name)
#             poison_name = "{}_{}_filtered_poison_sample.png".format(opt.dataset, opt.attack_mode)
#             poison_path = os.path.join(dir_temps, poison_name)
#
#             torchvision.utils.save_image(patterns_to_save, pattern_path, normalize=True, pad_value=1)
#             torchvision.utils.save_image(inputs_bd_to_save, poison_path, normalize=True, pad_value=1)
#
#             trigger_name = "{}_{}_filtered_trigger_sample.png".format(opt.dataset, opt.attack_mode)
#             trigger_path = os.path.join(dir_temps, trigger_name)
#             torchvision.utils.save_image(trigger_to_save, trigger_path, normalize=True, pad_value=1)
#
#             # 合并展示前 5 个样本的干净图像、特定模式、中毒图像和触发器
#             merged_images = torch.cat((inputs_clean_to_save, patterns_to_save, inputs_bd_to_save, trigger_to_save), dim=2)
#             file_name = "{}_{}_filtered_merged_samples.png".format(opt.dataset, opt.attack_mode)
#             file_path = os.path.join(dir_temps, file_name)
#             torchvision.utils.save_image(merged_images, file_path, normalize=True, pad_value=1)
#
#     if not epoch % 10:
#         tf_writer.add_scalars(
#             "Accuracy/lambda_div_{}/".format(opt.lambda_div),
#             {"Clean": acc_clean, "BD": acc_bd},
#             epoch,
#         )
#         tf_writer.add_scalars("Loss/lambda_div_{}".format(opt.lambda_div), {"CE": loss_ce}, epoch)
#
#     schedulerC.step()
#     schedulerG.step()


# # 相似性+多样性
# def train_step(
#         netC, netG, netM, optimizerC, optimizerG, schedulerC, schedulerG, train_dl1, epoch, opt, tf_writer
# ):
#     feature_extractor = PreActResNet18().to(opt.device)
#     feature_extractor.eval()  # 将特征提取器设为评估模式
#     netC.train()
#     netG.train()
#     print(" Training:")
#     total = 0
#     total_bd = 0
#     total_clean = 0
#
#     total_correct_clean = 0
#     total_bd_correct = 0
#
#     total_loss = 0
#     criterion = nn.CrossEntropyLoss()
#     criterion_div = nn.MSELoss(reduction="none")
#     for batch_idx, (inputs1, targets1) in enumerate(train_dl1):
#         optimizerC.zero_grad()
#         inputs1, targets1 = inputs1.to(opt.device), targets1.to(opt.device)
#         bs = inputs1.shape[0]
#         num_bd = int(opt.p_attack * bs)
#
#         # 生成初步的后门样本和筛选后的干净样本
#         inputs_bd, targets_bd, patterns1, trigger1, clean_inputs_filtered = create_bd(inputs1[:num_bd],
#                                                                                               targets1[:num_bd], netG,
#                                                                                               opt)
#
#         # 提取清洁样本和中毒样本的特征
#         features_clean = feature_extractor(clean_inputs_filtered)
#         features_bd = feature_extractor(inputs_bd)
#
#         # 计算余弦相似度并排序
#         similarity_scores = torch.nn.functional.cosine_similarity(features_clean, features_bd, dim=1)
#         top_similar_indices = torch.argsort(similarity_scores, descending=True)
#
#         # 根据 opt.p_attack * bs * m 计算采样数量
#         sample_size = int(opt.p_attack * bs * opt.m)
#         selected_indices = top_similar_indices[:sample_size]
#
#         # 使用相似性筛选后的中毒样本集合及其对应的模式和触发器
#         inputs_bd_filtered = inputs_bd[selected_indices]
#         targets_bd_filtered = targets_bd[selected_indices]
#         patterns_filtered = patterns1[selected_indices]
#         trigger_filtered = trigger1[selected_indices]
#         clean_inputs_filtered = clean_inputs_filtered[selected_indices]
#
#         # 多样性筛选步骤
#         # Step 1: 对筛选后的样本集进行K-均值聚类
#         kmeans = KMeans(n_clusters=opt.k_clusters, random_state=0, n_init=10).fit(
#             features_bd[selected_indices].detach().cpu().numpy())
#         cluster_labels = kmeans.labels_
#         cluster_centers = kmeans.cluster_centers_
#
#         # Step 2: 计算每个簇中需要选择的样本数量，确保均匀选择
#         cluster_sizes = np.array([np.sum(cluster_labels == k) for k in range(opt.k_clusters)])
#         total_size = np.sum(cluster_sizes)
#         sample_size2 = sample_size * opt.r
#         # 计算每个簇的选取数量 Nk
#         samples_per_cluster = (cluster_sizes / total_size) * sample_size2
#         # print(sample_size)
#         # print(sample_size2)
#         samples_per_cluster = np.round(samples_per_cluster).astype(int)  # 转为整数，以得到每个簇的样本数量 Nk
#
#         # Step 3: 对每个簇，选择远离簇心的样本
#         final_selected_indices = []
#         for cluster_idx in range(opt.k_clusters):
#             # 获取该簇内的样本索引
#             cluster_indices = np.where(cluster_labels == cluster_idx)[0]
#             cluster_features = features_bd[selected_indices][cluster_indices]
#
#             # 计算每个样本与簇心的距离
#             cluster_center = cluster_centers[cluster_idx]
#             distances = np.linalg.norm(cluster_features.detach().cpu().numpy() - cluster_center, axis=1)
#
#             # 选择距离簇心最远的 Nk 个样本
#             num_samples_to_select = min(samples_per_cluster[cluster_idx], len(cluster_indices))
#             farthest_indices = cluster_indices[np.argsort(distances)[-num_samples_to_select:]]
#             final_selected_indices.extend(farthest_indices)
#
#         # Step 4: 将所有簇中选出的触发样本集聚合，得到最终的触发集
#         final_selected_indices = np.array(final_selected_indices)
#
#         # 根据最终筛选的索引选择对应的样本
#         inputs_bd_final = inputs_bd_filtered[final_selected_indices]
#         targets_bd_final = targets_bd_filtered[final_selected_indices]
#         patterns_final = patterns_filtered[final_selected_indices]
#         trigger_final = trigger_filtered[final_selected_indices]
#         clean_inputs_final = clean_inputs_filtered[final_selected_indices]
#
#         # 提取前 5 个样本
#         inputs_bd_to_save = inputs_bd_final[:5]
#         inputs_clean_to_save = clean_inputs_final[:5]
#         patterns_to_save = patterns_final[:5]
#         trigger_to_save = trigger_final[:5]
#
#         # 合并输入和标签
#         total_inputs = torch.cat((inputs_bd_final, inputs1[num_bd:]), 0)
#         total_targets = torch.cat((targets_bd_final, targets1[num_bd:]), 0)
#
#         # 计算预测和损失
#         preds = netC(total_inputs)
#         loss_ce = criterion(preds, total_targets)
#
#         # 计算多样性损失
#         distance_images = criterion_div(inputs1[:num_bd], inputs1[num_bd: num_bd + num_bd])
#         distance_images = torch.mean(distance_images, dim=(1, 2, 3))
#         distance_images = torch.sqrt(distance_images)
#
#         patterns2 = creat_patttern(inputs1[num_bd: num_bd + num_bd], netG, netM, opt)
#         distance_patterns = criterion_div(patterns1, patterns2)
#         distance_patterns = torch.mean(distance_patterns, dim=(1, 2, 3))
#         distance_patterns = torch.sqrt(distance_patterns)
#
#         loss_div = distance_images / (distance_patterns + opt.EPSILON)
#         loss_div = torch.mean(loss_div) * opt.lambda_div
#
#         total_loss = loss_ce + loss_div
#         total_loss.backward()
#         optimizerC.step()
#         optimizerG.step()
#
#         total += bs
#         total_bd += num_bd
#         total_clean += bs - num_bd
#
#         # 计算准确率
#         total_correct_clean += torch.sum(
#             torch.argmax(preds[num_bd:], dim=1) == total_targets[num_bd:]
#         )
#         total_bd_correct += torch.sum(torch.argmax(preds[:num_bd], dim=1) == targets_bd)
#
#         total_loss += loss_ce.detach() * bs
#         avg_loss = total_loss / total
#
#         acc_clean = total_correct_clean * 100.0 / total_clean
#         acc_bd = total_bd_correct * 100.0 / total_bd
#
#         infor_string = "CE loss: {:.4f} - Clean Accuracy: {:.3f} | Backdoor Accuracy: {:.3f}".format(
#             avg_loss, acc_clean, acc_bd
#         )
#         progress_bar(batch_idx, len(train_dl1), infor_string)
#
#         # 可视化保存
#         if batch_idx == len(train_dl1) - 2:
#             dir_temps = os.path.join(opt.temps, opt.dataset)
#             if not os.path.exists(dir_temps):
#                 os.makedirs(dir_temps)
#
#             # 保存前 5 个样本的干净图像、特定模式、中毒图像和触发器
#             clean_name = "{}_{}_filtered_clean_sample.png".format(opt.dataset, opt.attack_mode)
#             clean_path = os.path.join(dir_temps, clean_name)
#             torchvision.utils.save_image(inputs_clean_to_save, clean_path, normalize=True, pad_value=1)
#
#             pattern_name = "{}_{}_filtered_pattern_sample.png".format(opt.dataset, opt.attack_mode)
#             pattern_path = os.path.join(dir_temps, pattern_name)
#             poison_name = "{}_{}_filtered_poison_sample.png".format(opt.dataset, opt.attack_mode)
#             poison_path = os.path.join(dir_temps, poison_name)
#
#             torchvision.utils.save_image(patterns_to_save, pattern_path, normalize=True, pad_value=1)
#             torchvision.utils.save_image(inputs_bd_to_save, poison_path, normalize=True, pad_value=1)
#
#             trigger_name = "{}_{}_filtered_trigger_sample.png".format(opt.dataset, opt.attack_mode)
#             trigger_path = os.path.join(dir_temps, trigger_name)
#             torchvision.utils.save_image(trigger_to_save, trigger_path, normalize=True, pad_value=1)
#
#             # 合并展示前 5 个样本的干净图像、特定模式、中毒图像和触发器
#             merged_images = torch.cat((inputs_clean_to_save, patterns_to_save, inputs_bd_to_save, trigger_to_save),
#                                       dim=2)
#             file_name = "{}_{}_filtered_merged_samples.png".format(opt.dataset, opt.attack_mode)
#             file_path = os.path.join(dir_temps, file_name)
#             torchvision.utils.save_image(merged_images, file_path, normalize=True, pad_value=1)
#
#         if not epoch % 10:
#             tf_writer.add_scalars(
#                 "Accuracy/lambda_div_{}/".format(opt.lambda_div),
#                 {"Clean": acc_clean, "BD": acc_bd},
#                 epoch,
#             )
#             tf_writer.add_scalars("Loss/lambda_div_{}".format(opt.lambda_div), {"CE": loss_ce}, epoch)
#
#         schedulerC.step()
#         schedulerG.step()



def eval(
        netC,
        netG,
        netM,
        optimizerC,
        optimizerG,
        schedulerC,
        schedulerG,
        test_dl1,

        epoch,
        best_acc_clean,
        best_acc_bd,

        opt,
):
    netC.eval()
    netG.eval()
    netM.eval()
    print(" Eval:")
    total = 0.0

    total_correct_clean = 0.0
    total_correct_bd = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch_idx, (inputs1, targets1) in enumerate(test_dl1):
            inputs1, targets1 = inputs1.to(opt.device), targets1.to(opt.device)
            bs = inputs1.shape[0]

            # 干净样本预测
            preds_clean = netC(inputs1)
            correct_clean = torch.sum(torch.argmax(preds_clean, dim=1) == targets1)
            total_correct_clean += correct_clean

            # 后门样本生成和预测
            inputs_bd, targets_bd, _, _, _ = create_bd(inputs1, targets1, netG,  opt)
            # inputs_bd, targets_bd, _, _, _ = create_bd(inputs1, targets1, netG, netM, opt)
            preds_bd = netC(inputs_bd)
            correct_bd = torch.sum(torch.argmax(preds_bd, dim=1) == targets_bd)
            total_correct_bd += correct_bd

            total += bs

            # 计算准确率
            avg_acc_clean = total_correct_clean * 100.0 / total
            avg_acc_bd = total_correct_bd * 100.0 / total

            infor_string = "Clean Accuracy: {:.3f} | Backdoor Accuracy: {:.3f}".format(
                avg_acc_clean, avg_acc_bd
            )
            progress_bar(batch_idx, len(test_dl1), infor_string)
        print(
            " Result: Best Clean Accuracy: {:.3f} - Best Backdoor Accuracy: {:.3f} ".format(
                best_acc_clean, best_acc_bd
            )
        )

    # 记录最好的准确率
    if avg_acc_clean > best_acc_clean:
        best_acc_clean = avg_acc_clean
    if avg_acc_bd > best_acc_bd:
        best_acc_bd = avg_acc_bd

    state_dict = {

        "netC": netC.state_dict(),
        "netG": netG.state_dict(),
        "netM": netM.state_dict(),
        "optimizerC": optimizerC.state_dict(),
        "optimizerG": optimizerG.state_dict(),
        "schedulerC": schedulerC.state_dict(),
        "schedulerG": schedulerG.state_dict(),
        "best_acc_clean": best_acc_clean,
        "best_acc_bd": best_acc_bd,
        # "best_acc_cross": best_acc_cross,
        "epoch": epoch,
        "opt": opt,
    }

    ckpt_folder = os.path.join(opt.checkpoints, opt.dataset, opt.attack_mode,opt.mode)
    if not os.path.exists(ckpt_folder):
        os.makedirs(ckpt_folder)
    ckpt_path = os.path.join(ckpt_folder, "{}_{}_ckpt.pth.tar".format(opt.attack_mode, opt.dataset))
    torch.save(state_dict, ckpt_path)

    # 保存评估结果到文本文件
    result_file_path = os.path.join(ckpt_folder, f"{opt.attack_mode}_{opt.dataset}_results.txt")
    with open(result_file_path, 'a') as file:
        file.write(f"Epoch: {epoch}\n")
        file.write(f"Best Clean Accuracy: {best_acc_clean:.3f}\n")
        file.write(f"Best Backdoor Accuracy: {best_acc_bd:.3f}\n")
        file.write(f"Clean Accuracy: {avg_acc_clean:.3f}\n")
        file.write(f"Backdoor Accuracy: {avg_acc_bd:.3f}\n")

    return best_acc_clean, best_acc_bd, epoch


# -------------------------------------------------------------------------------------
def train_mask_step(netM, optimizerM, schedulerM, train_dl1, train_dl2, epoch, opt, tf_writer):
    netM.train()
    print(" Training:")
    total = 0

    total_loss = 0
    criterion_div = nn.MSELoss(reduction="none")
    for batch_idx, (inputs1, targets1), (inputs2, targets2) in zip(range(len(train_dl1)), train_dl1, train_dl2):
        optimizerM.zero_grad()

        inputs1, targets1 = inputs1.to(opt.device), targets1.to(opt.device)
        inputs2, targets2 = inputs2.to(opt.device), targets2.to(opt.device)

        bs = inputs1.shape[0]
        masks1 = netM(inputs1)
        masks1, masks2 = netM.threshold(netM(inputs1)), netM.threshold(netM(inputs2))

        # Calculating diversity loss
        distance_images = criterion_div(inputs1, inputs2)
        distance_images = torch.mean(distance_images, dim=(1, 2, 3))
        distance_images = torch.sqrt(distance_images)

        distance_patterns = criterion_div(masks1, masks2)
        distance_patterns = torch.mean(distance_patterns, dim=(1, 2, 3))
        distance_patterns = torch.sqrt(distance_patterns)

        loss_div = distance_images / (distance_patterns + opt.EPSILON)
        loss_div = torch.mean(loss_div) * opt.lambda_div

        loss_norm = torch.mean(F.relu(masks1 - opt.mask_density))

        total_loss = opt.lambda_norm * loss_norm + opt.lambda_div * loss_div
        total_loss.backward()
        optimizerM.step()
        infor_string = "Mask loss: {:.4f} - Norm: {:.3f} | Diversity: {:.3f}".format(total_loss, loss_norm, loss_div)
        progress_bar(batch_idx, len(train_dl1), infor_string)

        # Saving images for debugging
        if batch_idx == len(train_dl1) - 2:
            dir_temps = os.path.join(opt.temps, opt.dataset, "masks")
            if not os.path.exists(dir_temps):
                os.makedirs(dir_temps)
            path_masks = os.path.join(dir_temps, "{}_{}_masks.png".format(opt.dataset, opt.attack_mode))
            torchvision.utils.save_image(masks1, path_masks, pad_value=1)

    if not epoch % 10:
        tf_writer.add_scalars(
            "Loss/lambda_norm_{}".format(opt.lambda_norm), {"MaskNorm": loss_norm, "MaskDiv": loss_div}, epoch
        )

    schedulerM.step()


def eval_mask(netM, optimizerM, schedulerM, test_dl1, test_dl2, epoch, opt):
    netM.eval()
    print(" Eval:")
    total = 0.0

    criterion_div = nn.MSELoss(reduction="none")
    for batch_idx, (inputs1, targets1), (inputs2, targets2) in zip(range(len(test_dl1)), test_dl1, test_dl2):
        with torch.no_grad():
            inputs1, targets1 = inputs1.to(opt.device), targets1.to(opt.device)
            inputs2, targets2 = inputs2.to(opt.device), targets2.to(opt.device)
            bs = inputs1.shape[0]
            masks1, masks2 = netM.threshold(netM(inputs1)), netM.threshold(netM(inputs2))

            # Calculating diversity loss
            distance_images = criterion_div(inputs1, inputs2)
            distance_images = torch.mean(distance_images, dim=(1, 2, 3))
            distance_images = torch.sqrt(distance_images)

            distance_patterns = criterion_div(masks1, masks2)
            distance_patterns = torch.mean(distance_patterns, dim=(1, 2, 3))
            distance_patterns = torch.sqrt(distance_patterns)

            loss_div = distance_images / (distance_patterns + opt.EPSILON)
            loss_div = torch.mean(loss_div) * opt.lambda_div

            loss_norm = torch.mean(F.relu(masks1 - opt.mask_density))

            infor_string = "Norm: {:.3f} | Diversity: {:.3f}".format(loss_norm, loss_div)
            progress_bar(batch_idx, len(test_dl1), infor_string)

    state_dict = {
        "netM": netM.state_dict(),
        "optimizerM": optimizerM.state_dict(),
        "schedulerM": schedulerM.state_dict(),
        "epoch": epoch,
        "opt": opt,
    }
    ckpt_folder = os.path.join(opt.checkpoints, opt.dataset, opt.attack_mode, "mask")
    if not os.path.exists(ckpt_folder):
        os.makedirs(ckpt_folder)
    ckpt_path = os.path.join(ckpt_folder, "{}_{}_ckpt.pth.tar".format(opt.attack_mode, opt.dataset))
    torch.save(state_dict, ckpt_path)
    return epoch


# -------------------------------------------------------------------------------------


def train(opt):
    # Prepare model related things
    if opt.dataset == "cifar10":
        netC = PreActResNet18().to(opt.device)
    elif opt.dataset == "gtsrb":
        netC = PreActResNet18(num_classes=43).to(opt.device)
    elif opt.dataset == "mnist":
        netC = NetC_MNIST().to(opt.device)
    else:
        raise Exception("Invalid dataset")

    netG = Generator(opt).to(opt.device)
    optimizerC = torch.optim.SGD(netC.parameters(), opt.lr_C, momentum=0.9, weight_decay=5e-4)
    optimizerG = torch.optim.Adam(netG.parameters(), opt.lr_G, betas=(0.5, 0.9))
    schedulerC = torch.optim.lr_scheduler.MultiStepLR(optimizerC, opt.schedulerC_milestones, opt.schedulerC_lambda)
    schedulerG = torch.optim.lr_scheduler.MultiStepLR(optimizerG, opt.schedulerG_milestones, opt.schedulerG_lambda)

    netM = Generator(opt, out_channels=1).to(opt.device)
    optimizerM = torch.optim.Adam(netM.parameters(), opt.lr_M, betas=(0.5, 0.9))
    schedulerM = torch.optim.lr_scheduler.MultiStepLR(optimizerM, opt.schedulerM_milestones, opt.schedulerM_lambda)

    # For tensorboard
    log_dir = os.path.join(opt.checkpoints, opt.dataset, opt.attack_mode,opt.mode)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_dir = os.path.join(log_dir, "log_dir")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    tf_writer = SummaryWriter(log_dir=log_dir)

    # Continue training ?
    ckpt_folder = os.path.join(opt.checkpoints, opt.dataset, opt.attack_mode,opt.mode)
    ckpt_path = os.path.join(ckpt_folder, "{}_{}_ckpt.pth.tar".format(opt.attack_mode, opt.dataset))
    if os.path.exists(ckpt_path):
        state_dict = torch.load(ckpt_path)
        netC.load_state_dict(state_dict["netC"])
        netG.load_state_dict(state_dict["netG"])
        netM.load_state_dict(state_dict["netM"])
        epoch = state_dict["epoch"] + 1
        optimizerC.load_state_dict(state_dict["optimizerC"])
        optimizerG.load_state_dict(state_dict["optimizerG"])
        schedulerC.load_state_dict(state_dict["schedulerC"])
        schedulerG.load_state_dict(state_dict["schedulerG"])
        best_acc_clean = state_dict["best_acc_clean"]
        best_acc_bd = state_dict["best_acc_bd"]
        opt = state_dict["opt"]
        print("Continue training")
    else:
        # Prepare mask
        best_acc_clean = 0.0
        best_acc_bd = 0.0
        best_acc_cross = 0.0
        epoch = 1

        # Reset tensorboard
        shutil.rmtree(log_dir)
        os.makedirs(log_dir)
        print("Training from scratch")

    # Prepare dataset
    train_dl1 = get_dataloader(opt, train=True)
    train_dl2 = get_dataloader(opt, train=True)
    test_dl1 = get_dataloader(opt, train=False)
    test_dl2 = get_dataloader(opt, train=False)

    # if epoch == 1:
    #     netM.train()
    #     for i in range(25):
    #         print(
    #             "Epoch {} - {} - {} | mask_density: {} - lambda_div: {}  - lambda_norm: {}:".format(
    #                 epoch, opt.dataset, opt.attack_mode, opt.mask_density, opt.lambda_div, opt.lambda_norm
    #             )
    #         )
    #         train_mask_step(netM, optimizerM, schedulerM, train_dl1, train_dl2, epoch, opt, tf_writer)
    #         epoch = eval_mask(netM, optimizerM, schedulerM, test_dl1, test_dl2, epoch, opt)
    #         epoch += 1
    # netM.eval()
    # netM.requires_grad_(False)

    for i in range(opt.n_iters):
        print(
            "Epoch {} - {} - {} | p_attack: {} - m: {} - lambda_div: {}:".format(
                epoch, opt.dataset, opt.attack_mode, opt.p_attack,opt.m, opt.lambda_div
            )
        )
        train_step(
            netC,
            netG,
            netM,
            optimizerC,
            optimizerG,
            schedulerC,
            schedulerG,
            train_dl1,
            # train_dl2,
            epoch,
            opt,
            tf_writer,
        )

        best_acc_clean, best_acc_bd, epoch = eval(
            netC,
            netG,
            netM,
            optimizerC,
            optimizerG,
            schedulerC,
            schedulerG,
            test_dl1,
            # test_dl2,
            epoch,
            best_acc_clean,
            best_acc_bd,
            # best_acc_cross,
            opt,
        )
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
