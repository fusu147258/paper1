环境配置
pip install -r requirements.txt

数据集下载
Download and organize MNIST data from its official website:

 bash mnist_download.sh

训练
Training code
Run command
python train.no.py --dataset <datasetName> --attack_mode <attackMode>
The trained model with be saved at the path `checkpoints/<datasetName>/<attackMode>/<attackMode>_<datasetName>_ckpt.pth.tar`

评估
Run command
python eval.py --dataset <datasetName> --attack_mode <attackMode>

防御
We put code of three defense methods used in our paper inside the folder `defenses`. 
* **Fine-Pruning**
python fine-pruning-mnist.py --dataset mnist --attack_mode <attackMode> --outfile mnist_<attackMode>.txt
python fine-pruning-cifar10-gtsrb.py --dataset cifar10 --attack_mode <attackMode> --outfile cifar10_<attackMode>.txt
python fine-pruning-gtrsb-gtsrb.py --dataset gtsrb --attack_mode <attackMode> --outfile gtsrb_<attackMode>.txt
* **Neural Cleanse**
python neural_cleanse.py --dataset <datasetName> --attack_mode <attackMode>
* **STRIP**
python STRIP.py --dataset <datasetName> --attack_mode <attackMode>