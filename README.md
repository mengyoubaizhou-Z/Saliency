# Saliency

用 PyTorch 和 TranSalNet_Dense 预测人眼注视位置。输入一幅图像，模型输出与原图同尺寸的 16 位灰度 PNG。项目包含单图预测、按验证集 CC 早停的全网微调，以及原图分辨率上的显著图评测。

模型以 DenseNet-161 为骨干，在三个特征尺度上各使用两层 Transformer，逐级融合特征并输出单通道显著图。共有 76,560,065 个参数，能直接加载作者在 SALICON 上训练的完整 Dense 权重。[论文](https://arxiv.org/abs/2110.03593) · [上游实现](https://github.com/LJOVO/TranSalNet/tree/a2aba83e3b8f54c47b712511bf4f515f236326ed)

## 单图预测

以下命令在仓库根目录执行。环境文件使用 Python 3.11 和带 CUDA 12.8 的 PyTorch 2.11 Linux 软件包。

```bash
conda env create -f environment.yml
conda activate saliency
mkdir -p weights
```

下载作者的 `TranSalNet_Dense.pth`，放在 `weights/` 下。该文件的 SHA-256 为 `6e06313ecd67ebccfbc4e4bb31493b66ed919f0e552b3f12bad0928c2e8e33f8`。将示例中的 `photo.jpg` 换成自己的图片路径，即可用作者权重运行预测。默认自动选择 GPU 或 CPU，也可显式指定 `--device cpu`。[作者权重下载](https://drive.google.com/file/d/1JVTYq5UE6Q0OHoOVoXWF5WW5w42jlM1T/view) · [上游权重说明](https://github.com/LJOVO/TranSalNet#pretrained-models)

```bash
python predict.py --checkpoint weights/TranSalNet_Dense.pth --image photo.jpg --out prediction.png
```

## 数据与微调

从课程页面下载训练集和测试集，解压至仓库同级的 `DATA/` 目录。每个数据集都包含 `Stimuli/<类别>/<文件名>` 和 `FIXATIONMAPS/<类别>/<同名文件>`，分别存放原图和真实注视密度图。数据位于其他位置时，通过 `--train-root` 和 `--test-root` 指定各自的数据集根目录。[课程数据及任务说明](https://github.com/whale2133/Machine-Learning-Class-Assignment26#数据获取)

```bash
python train.py --weights weights/TranSalNet_Dense.pth \
  --train-root ../DATA/3-Saliency-TrainSet --out runs/my_dense_run \
  --lr 5e-6 --patience 6
```

`--out` 指向一个新目录。训练以种子 42 按类别抽取验证图，采用 AdamW、批量 4、权重衰减 1e-4。编码器和解码器初始学习率分别为 5e-7 和 5e-6。输入保持 BGR 通道顺序，按比例缩放并补边至 288×384。在有效区域优化 `KL(真值 || 预测) + 1 − CC`。验证 CC 连续 3 轮未创新高时学习率减半，连续 6 轮未创新高时早停。训练目录内的 `best.pt` 保存验证 CC 最高的权重，`history.csv` 和 `split.json` 分别记录逐轮指标和样本划分。

## 评测

`evaluate.py` 调用课程提供的 CC 和 KLD 函数。首次评测前，将此次实验使用的固定版本 `metric.py` 下载到仓库根目录。该文件的 SHA-256 为 `1c5fbcb8f132c7ee18b69d57a6b91b3d30318d7ccabde901011da183f3739662`。单图预测、微调和单元测试可独立运行。[课程指标原文件](https://github.com/whale2133/Machine-Learning-Class-Assignment26/blob/6b9a0c707492cc0ca8fd4f0d45ff640937ff9948/metric.py)

```bash
curl -fL https://raw.githubusercontent.com/whale2133/Machine-Learning-Class-Assignment26/6b9a0c707492cc0ca8fd4f0d45ff640937ff9948/metric.py -o metric.py
python evaluate.py --checkpoint runs/my_dense_run/best.pt --split both \
  --train-root ../DATA/3-Saliency-TrainSet --test-root ../DATA/3-Saliency-TestSet
```

预测裁去补边并恢复到原图尺寸后逐图计分，再对图像等权平均。每个评测子目录包含 `summary.json`、`by_category.csv`、`per_image.csv` 和 `examples.png`。使用 `--save-maps` 可额外保存每幅预测图。

| 指标 | 含义与计算方式 |
| --- | --- |
| CC ↑ | 原图尺寸上的像素相关系数。常量图的 CC 无定义，`valid_cc` 给出有效样本数。 |
| KLD ↓ | 将两图各自归一化为单位质量，计算真实分布到预测分布的 KL 散度。 |
| SIM ↑ | 两个单位质量分布逐像素取较小值后求和，表示重叠的概率质量。 |
| EMD ↓ | 保持宽高比，缩至最长边 32 格，求解二维最优运输。运输距离以原图对角线为单位。 |
| SSIM ↑ | 两图分别按峰值归一化，在原图上使用 11×11 高斯窗口、σ=1.5 和总体协方差计算局部结构相似度。 |

## 课程实验结果

共 20 个类别，1,600 幅官方训练图按类别划分为 1,440 幅拟合图和 160 幅验证图，另有 400 幅独立测试图。微调前的验证 CC 为 0.61759，第 7 轮取得最高验证 CC 0.87708，第 13 轮触发早停。训练日志在网络输入的有效区域计算验证 CC，下表用第 7 轮权重在原图尺寸复评。[早停记录](runs/transalnet_dense_earlystop/training_summary.json)

| 数据范围 | 图像数 | CC ↑ | KLD ↓ | SIM ↑ | EMD ↓ | SSIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 独立测试集 | 400 | 0.87746 | 0.28575 | 0.74085 | 0.03263 | 0.77209 |
| 拟合子集 | 1,440 | 0.89253 | 0.26141 | 0.75581 | 0.02967 | 0.77718 |
| 验证子集 | 160 | 0.87705 | 0.28267 | 0.74145 | 0.03296 | 0.76694 |
| 官方训练集整体 | 1,600 | 0.89098 | 0.26354 | 0.75437 | 0.03000 | 0.77616 |

![各轮拟合与验证的损失、CC 和 KLD](runs/transalnet_dense_earlystop/curves.png)

## 测试与许可证

```bash
python -m unittest discover -s tests -v
```

本项目新增代码采用 MIT 许可证。改编自 TranSalNet 的模型代码保留原作者的版权和许可声明。课程数据、指标脚本及预训练权重由各自的来源提供。[项目许可证](LICENSE) · [上游许可证](LICENSE.TranSalNet)
