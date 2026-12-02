import argparse
from datetime import datetime
import os
import random
import numpy as np
import yaml


from pytorch_lightning.loggers import CSVLogger
import torch
from tqdm import tqdm

from models import DepMamba_milkme_latecat,DepMamba_milkme_earlycat
from datasets import get_MILKmeCAT_dataloader

from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score


CONFIG_PATH = "./config/config_milkmeCAT_256layer2.yaml"

def convert_to_three_class(label):
    if label == 0:
        return 0  # 类别0
    elif label == 2 or label == 1 or label == 3:
        return 1  # 类别1
    elif label == 4:
        return 2  # 类别2
    
def convert_to_two_class(label):
    if label in [0,1]:
        return 0  # 类别0
    elif label in [2,3,4]:
        return 1  # 类别1

def parse_args():
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    parser = argparse.ArgumentParser(
        description="Train and test a model."
    )
    # arguments whose default values are in config.yaml
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--train_gender", type=str)
    parser.add_argument("--test_gender", type=str)
    parser.add_argument(
        "-m", "--model", type=str,
    )
    parser.add_argument("-e", "--epochs", type=int)
    parser.add_argument("-sd", "--seed", type=int)
    parser.add_argument("-bs", "--batch_size", type=int)
    parser.add_argument("-lr", "--learning_rate", type=float)
    parser.add_argument("-ds", "--dataset", type=str)
    parser.add_argument("-g", "--gpu", type=str)
    parser.add_argument("-wdb", "--if_wandb", type=bool)
    parser.add_argument("-tqdm", "--tqdm_able", type=bool)
    parser.add_argument("-tr", "--train", type=bool)
    parser.add_argument("-ts", "--test", type=bool)
    parser.add_argument("-d", "--device", type=str, nargs="*")
    parser.set_defaults(**config)
    args = parser.parse_args()

    nowMark = datetime.now().strftime('%Y%m%d-%H%M%S')
    name = args.save_dir.split('/')[-1]
    trainMark = f'MILK_ME1031_bs{args.batch_size}_lr{args.learning_rate}_{name}-2-{nowMark}'

    args.log_dir = f'/data2/zqy/DepMamba/logs/{trainMark}'
    if not os.path.isdir(args.log_dir): os.makedirs(args.log_dir)
    trainLogger = CSVLogger(args.log_dir, name=f"train-{trainMark}")
    valLogger = CSVLogger(args.log_dir, name=f"val-{trainMark}")
    testLogger = CSVLogger(args.log_dir, name=f"test-{trainMark}")
    # os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    return args,trainLogger,valLogger,testLogger

def recognition_evaluation(final_gt, final_pred, data, show=False):
    if data == 'lmvd':
        label_dict = { 'negative' : 0, 'positive' : 1, 'surprise' : 2 }
    elif data == 'MILK':
        label_dict = { 'verydislike' : 0, 'dislike' : 1, 'neutral' : 2, 'like': 3, 'verylike': 4 }
    
    #Display recognition result
    f1_list = []
    ar_list = []
    try:
        for emotion, emotion_index in label_dict.items():
            gt_recog = [1 if x==emotion_index else 0 for x in final_gt]
            pred_recog = [1 if x==emotion_index else 0 for x in final_pred]
            try:
                f1_recog, ar_recog = confusionMatrix(gt_recog, pred_recog)
                f1_list.append(f1_recog)
                ar_list.append(ar_recog)
            except Exception as e:
                pass
        UF1 = np.mean(f1_list)
        UAR = np.mean(ar_list)
        # print('UAR: {:.4f}'.format(UAR) + '\n')
        # print('UF1: {:.4f}'.format(UF1) + '\n')
        return UF1, UAR, f1_list, ar_list
    except:
        return '', '', '', ''
    
def confusionMatrix(gt, pred, show=False):#混淆矩阵
        TN, FP, FN, TP = confusion_matrix(gt, pred).ravel()
        f1_score = (2*TP) / (2*TP + FP + FN)
        num_samples = len([x for x in gt if x==1])
        if num_samples == 0:
            # 处理没有值为1的样本的情况
            # 你可能希望将 average_recall 设置为0或采取其他操作。
            average_recall = 0
        else:
            average_recall = TP / num_samples
        return f1_score, average_recall

def train_epoch(
    net, train_loader, loss_fn, optimizer, device, 
    current_epoch, total_epochs, tqdm_able):
    """One training epoch.
    """
    net.train()
    sample_count = 0
    running_loss = 0.
    correct_count = 0

    with tqdm(train_loader, desc=f"Training epoch {current_epoch}/{total_epochs}",
        leave=False, unit="batch", disable=tqdm_able) as pbar:
        for x1, y, mask in pbar:
            # print(x.shape,y.shape)
            x1, y, mask = x1.to(device), y.to(device).unsqueeze(1), mask.to(device)
            y_pred = net(x1, mask)
            
            loss = loss_fn(y_pred, y.view(-1).long())
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            sample_count += x1.shape[0]
            running_loss += loss.item() * x1.shape[0]
            # binary classification with only one output neuron
            # pred = (y_pred > 0.).int()
            pred = torch.argmax(y_pred, dim=1)
            correct_count += (pred == y.squeeze()).sum().item()

            pbar.set_postfix({
                "loss": running_loss / sample_count,
                "acc": correct_count / sample_count,
            })

    print(f"train_loss: {running_loss / sample_count}, train_acc: {correct_count / sample_count}")
    return {
        "loss": running_loss / sample_count,
        "acc": correct_count / sample_count,
    }


def val(
    net, val_loader, loss_fn, device, tqdm_able):
    """Test the model on the validation / test set.
    """
    net.eval()
    sample_count = 0
    running_loss = 0.
    subPred, subTruth = [], []

    with torch.no_grad():
        with tqdm(
            val_loader, desc="Validating", leave=False, unit="batch", disable=tqdm_able
        ) as pbar:
            for x1, y, mask in pbar:
                # print(x.shape,y.shape)
                x1, y, mask = x1.to(device), y.to(device).unsqueeze(1), mask.to(device)
                y_pred = net(x1, mask)

                loss = loss_fn(y_pred, y.view(-1).long())

                sample_count += x1.shape[0]
                running_loss += loss.item() * x1.shape[0]

                pred = torch.argmax(y_pred, dim=1).detach().cpu().numpy().tolist()
                y_truth = y.view(-1).detach().cpu().numpy().tolist()
                subPred.extend(pred)
                subTruth.extend(y_truth)
                # 计算准确率、精确率、召回率和 F1 分数
                accuracy = accuracy_score(y_truth, pred)
                precision = precision_score(y_truth, pred, average='macro',zero_division=0)
                recall = recall_score(y_truth, pred, average='macro',zero_division=0)
                F1_score = f1_score(y_truth, pred, average='macro',zero_division=0)

                l = running_loss / sample_count

                pbar.set_postfix({
                    "loss": l, "acc": accuracy,
                    "precision": precision, "recall": recall, "f1": F1_score,
                })

    l = running_loss / sample_count
    accuracy = accuracy_score(subTruth, subPred)
    precision = precision_score(subTruth, subPred, average='macro',zero_division=0)
    recall = recall_score(subTruth, subPred, average='macro',zero_division=0)
    F1_score = f1_score(subTruth, subPred, average='macro',zero_division=0)
    print(f"val_loss: {l}, val_acc: {accuracy}")
    return {
        "loss": l, "acc": accuracy,
        "precision": precision, "recall": recall, "f1": F1_score,
        "sub_pred":subPred, "sub_truth":subTruth
    }

def load_model_weights(model, weight_path, use_multi_gpu=True):
    """
    自动处理模型权重的前缀，如果使用多GPU（DataParallel）保存的权重，则自动加上'module.'前缀；
    如果使用单GPU训练，则去除'module.'前缀。

    参数：
    - model: 要加载权重的模型
    - weight_path: 权重文件路径
    - use_multi_gpu: 如果为True，表示权重是用多GPU训练（即包含'module.'前缀），如果为False，则表示使用单GPU训练
    """
    # 加载权重文件
    state_dict = torch.load(weight_path)
    
    # 判断是否使用多GPU训练，根据use_multi_gpu自动加或去除"module."前缀
    if use_multi_gpu:
        new_state_dict = {}
        for key, value in state_dict.items():
            # 如果权重没有"module."前缀，则加上它
            if not key.startswith('module.'):
                new_key = 'module.' + key
            else:
                new_key = key
            new_state_dict[new_key] = value
        state_dict = new_state_dict
    else:
        new_state_dict = {}
        for key, value in state_dict.items():
            # 如果权重有"module."前缀，则去除它
            if key.startswith('module.'):
                new_key = key[7:]  # 去掉"module."
            else:
                new_key = key
            new_state_dict[new_key] = value
        state_dict = new_state_dict
    return state_dict


def main():
    args,trainLogger,valLogger,testLogger = parse_args()
    args.data_dir = os.path.join(args.data_dir)
    seed = args.seed
    for i_iter in range(1):
        print(args)
        # Build Save Dir
        os.makedirs(f"{args.save_dir}/{args.dataset}_{args.model}_{str(i_iter)}", exist_ok=True)
        os.makedirs(f"{args.save_dir}/{args.dataset}_{args.model}_{str(i_iter)}/checkpoints", exist_ok=True)

        all_pred = []
        all_truth = []
        # 增加sub文件读取，改为loso，增加全局指标
        if args.dataset=='lmvd':
            sub_path = "/data2/zqy/DepMamba/All_sub.txt"
        elif args.dataset=='MILK':
            sub_path = "/data2/zqy/DepMamba/milkAll_sub.txt"

        with open(sub_path,'r') as f:
            # lines = f.readlines()  # Read all lines into a list
            # f = lines[38:]
            # f = lines[0:37]
            # f = lines[140:]
            for sub in f:
                sub = sub.strip()
                print(sub)
                # sub = 'sub36'
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                
                # construct the model
                if args.model == "DepMamba":
                    if args.dataset=='MILK':
                        net = DepMamba_milkme_latecat(**args.mmmamba_MILK)# mmmamba_lmvd mmmamba
                        # net = DepMamba_milkme_earlycat(**args.mmmamba_MILK)
                else:
                    raise NotImplementedError(f"The {args.model} method has not been implemented by this repo")              
                net = net.to(args.device[0])
                multi_gpu = False
                if len(args.device) > 1:
                    multi_gpu = True
                    net = torch.nn.DataParallel(net, device_ids=args.device)
                
                # prepare the data
                if args.dataset=='MILK':
                    if args.train:
                        train_loader = get_MILKmeCAT_dataloader(
                            args.data_dir, sub, args.batch_size, args.train_gender, aug=False, train=True
                        )
                    if args.val:
                        val_loader = get_MILKmeCAT_dataloader(
                            args.data_dir, sub, args.batch_size, args.test_gender, aug=False, train=False
                        )
                    if args.test:
                        test_loader = get_MILKmeCAT_dataloader(
                            args.data_dir, sub, args.batch_size, args.test_gender, aug=False, train=False
                        )

                # set other training components
                loss_fn = torch.nn.CrossEntropyLoss()
                optimizer = torch.optim.Adam(net.parameters(), lr=args.learning_rate)

                best_val_acc = -1.0
                best_test_acc = -1.0
                if args.train:
                    for epoch in range(args.epochs):
                        train_results = train_epoch(
                            net, train_loader, loss_fn, optimizer, 
                            args.device[0], epoch, args.epochs, args.tqdm_able
                        )
                        trainLogger.log_metrics({
                            "sub":sub,
                            "loss": train_results['loss'],
                            "acc": train_results['acc'],
                        }, step=epoch)
                        trainLogger.save()
                        
                        if args.val:
                            val_results = val(net, val_loader, loss_fn, args.device[0],args.tqdm_able)
                            valLogger.log_metrics({
                                'sub':sub,
                                "loss": val_results['loss'],
                                "acc": val_results['acc'],
                                "pred":val_results['sub_pred'],
                                "truth":val_results['sub_truth'],
                            }, step=epoch)
                            valLogger.save()
                            val_acc = (val_results["acc"]+val_results["f1"])/2.0
                            
                            with open(f'/data2/zqy/DepMamba/logs/{sub}_test.txt','a') as f:    
                                test_result_str = f"\npred: {val_results['sub_pred']}" \
                                    f"\ntruth:{val_results['sub_truth']}"
                                f.write(test_result_str)

                            if val_acc > best_val_acc:
                                print(f"epoch:{epoch}, sub_pred:{val_results['sub_pred']},sub_truth{val_results['sub_truth']}")
                                best_val_acc = val_acc
                                torch.save(net.state_dict(),f"{args.save_dir}/{args.dataset}_{args.model}_{str(i_iter)}/checkpoints/{sub}_bestModel.pt")
                        else:
                            torch.save(net.state_dict(),f"{args.save_dir}/{args.dataset}_{args.model}_{str(i_iter)}/checkpoints/allTrain_Model_ep{epoch}.pt")
                        
                        if val_results['acc'] == 1.0:
                            break 

                if args.test:
                    # load the best model for testing
                    with torch.no_grad():
                        # print(net.state_dict().keys())
                        # print(torch.load(f"{args.save_dir}/MILK_DepMamba_0/checkpoints/{sub}_bestModel.pt", map_location=args.device[0]).keys())
                        # net.load_state_dict(
                        #     torch.load(f"{args.save_dir}/MILK_DepMamba_0/checkpoints/{sub}_bestModel.pt", map_location=args.device[0])
                        #     # torch.load(f"{args.save_dir}/{sub}_bestModel.pt", map_location=args.device[0])
                        # )
                        new_state_dict= load_model_weights(net, f"{args.save_dir}/MILK_DepMamba_0/checkpoints/{sub}_bestModel.pt", 
                                            use_multi_gpu=multi_gpu)
                        net.load_state_dict(new_state_dict)
                        net.eval()
                        test_results = val(net, test_loader, loss_fn, args.device[0],args.tqdm_able)
                        print(f"{sub} Test results:")
                        print(test_results)

                        # 对预测结果和真实标签进行转换
                        # test_results['sub_pred'] = [convert_to_two_class(pred) for pred in test_results['sub_pred']]
                        # test_results['sub_truth'] = [convert_to_two_class(truth) for truth in test_results['sub_truth']]

                        all_pred.extend(test_results['sub_pred'])
                        all_truth.extend(test_results['sub_truth'])

                        all_accuracy = accuracy_score(all_truth, all_pred)
                        all_precision = precision_score(all_truth, all_pred, average='macro',zero_division=0)
                        all_recall = recall_score(all_truth, all_pred, average='macro',zero_division=0)
                        all_F1_score = f1_score(all_truth, all_pred, average='macro',zero_division=0)
                        UF1, UAR, f1_list, ar_list = recognition_evaluation(all_truth, all_pred, args.dataset, show=True)
                        testLogger.log_metrics({
                                "F1_list":f1_list,
                                "Recall_list":ar_list,
                                "all_accuracy":all_accuracy,
                                "all_F1_score":all_F1_score,
                                "UF1": UF1,
                                "UAR":UAR,
                                'sub':f"Until{sub}",
                            })
                        testLogger.save()
                        print(f"\nUntil {sub}")
                        print((f"UF1:{UF1}, UAR:{UAR}, \nF1_list:{f1_list}\nRecall_list:{ar_list}"))
                        print((f"all_accuracy:{all_accuracy}, all_F1_score:{all_F1_score}"))


if __name__ == '__main__':
    main()