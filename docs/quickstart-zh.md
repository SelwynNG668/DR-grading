# 中文快速启动

这份说明从一个全新的环境开始，带你完成安装、测试、训练和预测。

> 本项目仅供科研和教学，不可用于临床诊断、治疗或自动医疗决策。

## 1. 准备环境

需要 Python 3.10 或更高版本。真实数据训练推荐使用 NVIDIA GPU；代码也支持
CPU 和 Apple Silicon 的 MPS。

```bash
git clone https://github.com/YOUR_USERNAME/DR-grading.git
cd DR-grading

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Windows PowerShell 激活命令：

```powershell
.venv\Scripts\Activate.ps1
```

## 2. 先跑一个不需要医学数据的测试

生成 15 张合成图片：

```bash
python scripts/create_demo_data.py --output data/demo
```

执行一轮 CPU 训练：

```bash
dr-train \
  --data-root data/demo \
  --train-csv data/demo/train.csv \
  --val-csv data/demo/val.csv \
  --output-dir runs/smoke \
  --image-size 64 \
  --epochs 1 \
  --batch-size 5 \
  --workers 0 \
  --weights none \
  --device cpu
```

成功后会生成：

```text
runs/smoke/
├── best.pt
├── last.pt
├── history.json
└── run.json
```

继续测试预测：

```bash
dr-predict \
  --checkpoint runs/smoke/best.pt \
  --input data/demo/images/class_0_0.png
```

合成数据只能检查程序是否能运行，不能代表模型具备医学识别能力。

## 3. 准备自己的数据

图片不能上传到 GitHub。建议采用下面的目录：

```text
data/my_dataset/
├── images/
├── train.csv
└── val.csv
```

CSV 第一行必须为 `image,label`：

```csv
image,label
images/example_001.jpg,0
images/example_002.jpg,2
```

标签含义：

| 标签 | 含义 |
| ---: | --- |
| 0 | 无糖尿病视网膜病变 |
| 1 | 轻度 |
| 2 | 中度 |
| 3 | 重度 |
| 4 | 增殖期 |

CSV 中必须使用相对于 `--data-root` 的路径，不能写带有个人主目录或盘符的
本地绝对路径。

## 4. 正式训练

```bash
dr-train \
  --data-root data/my_dataset \
  --train-csv data/my_dataset/train.csv \
  --val-csv data/my_dataset/val.csv \
  --output-dir runs/resnet18 \
  --arch resnet18 \
  --image-size 224 \
  --epochs 30 \
  --batch-size 16 \
  --device auto
```

默认会下载 ImageNet 预训练权重。无法联网时加上 `--weights none`，但通常会
降低收敛速度和最终效果。

显存不足时依次尝试：

1. 将 `--batch-size 16` 改为 `8` 或 `4`；
2. 使用 `--arch resnet18`；
3. 将 `--image-size 224` 改小，但可能损失微小病灶信息。

## 5. 验证与预测

验证模型：

```bash
dr-evaluate \
  --checkpoint runs/resnet18/best.pt \
  --data-root data/my_dataset \
  --csv data/my_dataset/val.csv
```

预测单张图片：

```bash
dr-predict \
  --checkpoint runs/resnet18/best.pt \
  --input path/to/fundus.jpg
```

预测整个文件夹并保存 CSV：

```bash
dr-predict \
  --checkpoint runs/resnet18/best.pt \
  --input path/to/images \
  --output outputs/predictions.csv
```

生成 Grad-CAM 热图：

```bash
dr-explain \
  --checkpoint runs/resnet18/best.pt \
  --image path/to/fundus.jpg \
  --output outputs/gradcam.png
```

热图只能辅助排查模型关注区域，不能作为病灶分割结果或医学证据。

## 6. 常见问题

### 找不到 `dr-train`

确认虚拟环境已激活，并重新执行：

```bash
python -m pip install -e .
```

也可以直接运行：

```bash
python -m dr_grading.train --help
```

### CUDA 不可用

先运行：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

若返回 `False`，使用 `--device cpu`，或按照 PyTorch 对应系统与 CUDA 版本的
官方安装方式重新安装。

### 数据清单报错

检查 CSV：

- 必须存在 `image` 和 `label` 两列；
- 标签只能是 0、1、2、3、4；
- 图片路径相对于 `--data-root`；
- 图片文件确实存在；
- 不要把患者姓名、身份证号或医院号写入文件名。
