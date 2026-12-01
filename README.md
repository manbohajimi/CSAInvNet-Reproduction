# CSAInvNet 个人复现 · 三维 GPR 反演

本仓库是 **manbohajimi 对 CSAInvNet 的个人非官方 PyTorch 复现**。实现依据原论文的框架图、方法描述与公式。已验证模型前向、梯度和各阶段训练接口。原论文报告的反演精度尚待独立复验。

依据 Wu 等在 IEEE TGRS 2025 发表的 CSAInvNet，实现从稀疏 B-scan 到三维材料分布的完整 PyTorch 模型。论文第 III 节、图 1–10 和式 (1)–(21) 是模型依据，第 IV-A 节给出分阶段训练设置。本目录交付源码、训练与推理入口。默认配置共有 **42,691,007 个参数**，含两个训练用判别器。[论文 DOI](https://doi.org/10.1109/TGRS.2025.3596716) · [作者论文页](https://faculty.cumt.edu.cn/LMG/en/lwcg/198418/content/160783.htm)

## 输入与输出

输入为单通道浮点张量 `[B,1,N,H,W]`。`N` 是等距测线数，`H,W` 是一张 B-scan 的两个轴。同一数据集使用固定幅值标定。按图 1 和第 IV-B 节的奇偶测线实验，每对相邻输入之间生成一条中线，得到 `2N-1` 条。输入原值保留在加密体的偶数数组下标；去杂波网络随后处理加密体的每一张切片。

```python
import torch
from csainvnet import CSAInvNet, Inverter3D

model = CSAInvNet().eval()
with torch.inference_mode():
    x = torch.rand(1, 1, 8, 64, 64)
    result = model(x, frame_batch=2, return_stages=True)
    p = result["probabilities"]   # [1,3,15,64,64]，材料类别方向做 softmax
    material_id = p.argmax(1)    # [1,15,64,64]
```

默认建模煤层背景、空洞、夹矸三类。类别顺序由训练数据定义。给定各类的物理介电常数，可按预测类别查表恢复介电常数体。单独调用 `Inverter3D` 时，输入为已加密、已去杂波的 `[B,1,D,H,W]`，输出为从粗到细的四组 logits，均已上采样到目标网格。最后一组对应最终预测。

## 图、公式与实现对照

| 论文位置 | 代码 | 可核对的结构 |
| --- | --- | --- |
| 图 1 | [三阶段模型](csainvnet/model.py) | 插值 → 去杂波 → 三维反演。去杂波阶段的推理路径经过 UCAD 和生成器 Gn。 |
| 图 2–4，式 (1)–(7) | [测线插值](csainvnet/interpolation.py) | 共享 CNN 提取原分辨率、1/2、1/4 特征，跨尺度嵌入后在 1/8、1/16 分辨率执行双向 BSA。局部 Q/K 产生的同一组权重分别聚合 V 和邻域坐标偏移。按位置 t 缩放双向位移，再 warp 图像和特征，RefineNet 输出残差。 |
| 图 5–7，式 (10)–(14) | [DCCycleGAN](csainvnet/declutter.py) | 6 步 UCAD 用原图、上一步掩膜和 ConvLSTM 状态逐步估计杂波。Gn/Gc 各自接收图像与掩膜，生成后重新估计掩膜以闭环。两个生成器各有两条跳连和膨胀率 2、4、8、16 的卷积。Dn/Dc 各有三个图像尺度。 |
| 图 8–9，式 (15)–(16) | [EncoderStage](csainvnet/inverter.py) | 四级编码宽度 C、2C、4C、8C。每级串行三次卷积，残差相加后做 3D dropout。第 3、4 级增加膨胀率 1、2、4 的并行分支，拼接后用点卷积融合。 |
| 图 8、10，式 (17)–(21) | [ASPP、CBAM 与解码器](csainvnet/inverter.py) | ASPP 具有点卷积、膨胀率 2、12、18 和全局池化五支。解码特征宽度为 8C、12C、6C、3C；三个跳连拼接处均有通道注意力和空间注意力。保留各尺度的残差加法与四个独立监督头。 |
| 式 (8)–(14)，图 5、8 | [损失函数](csainvnet/objectives.py) | 插值组合 MAE、1−MS-SSIM、MSE 加参数平方和。去杂波包含 clean 零掩膜约束、clutter 残差约束、两域对抗、双向循环及 VGG-16 感知项。式 (13) 的特征比较对象为生成的干净图和输入杂波图。 |

### 论文留白和图文差异

- 图 4 给出两个 Transformer 尺度、局部邻域示意和 RefineNet 接口，未列出每层参数。本实现取基础宽度 16、两个尺度各 2 块、单头双向局部 3×3 窗口，边缘排除越界邻居。三级卷积位移估计与 U 形残差细化参考论文文献 [18]；反向采样采用负的前向位移近似，双向融合以 t 为权重。跨尺度嵌入、边界条件和细化层接线均为本实现的选择。[文献 18 的论文与实现](https://github.com/MCG-NJU/EMA-VFI)
- 图 7 的生成器与 UCAD 首层为 4 通道，生成器末层为 3 通道。这里将同一幅灰度 B-scan 复制为 3 通道后拼接 1 通道掩膜，回到体数据时取 3 通道均值。UCAD 六步共享参数，初始掩膜和状态取零，`ResBlocks ×10` 解释为十个双卷积残差块。生成器两条跨尺度跳连用点卷积和最近邻上采样对齐后相加；ConvT 后使用反射填充与步长 1 的均值池化。
- 第 III-B 节文字写判别器经过三层卷积。图 7(b) 明确标出了四次步长 2 的卷积和最后的点卷积，本实现按图设为 3→64→128→256→512→1，在三个尺度使用独立权重。训练用 BCEWithLogits 计算 sigmoid 交叉熵。
- 式 (15) 将 dropout 放在残差相加后，图 8 的箭头位置略有差异。编码器采用式 (15) 的顺序，按图 8 图例使用 Conv3D+BN+ReLU，深两级再按式 (16) 处理。基础宽度 C=16、dropout=0.2、CBAM 压缩比 16 和空间卷积核 7 均为实现取值。
- 论文未给出插值权重的更新公式、正则系数、VGG 截取层、各项损失权重或三维反演的训练损失。默认用指数滑动均值的倒数对三个插值项归一化，衰减 0.99、L2 系数 1e−6。MS-SSIM 使用五尺度高斯窗口，小特征图缩小窗口。感知项取 ImageNet VGG-16 的 relu3_3，平方范数按元素求均值。对抗、循环、掩膜和感知项权重依次为 1、10、1、1。反演采用四头等权交叉熵；实测联合训练的三个阶段等权。

## 分阶段训练

在本目录下运行脚本。本机验证环境为 Python 3.10、PyTorch 2.9.1、torchvision 0.24.1、NumPy 和 SciPy。训练入口在 [train.py](train.py)，每个阶段的参数更新在 [training.py](csainvnet/training.py)。

| 阶段 | 每个样本的文件和数组 | 训练设置 |
| --- | --- | --- |
| `gan` | 训练目录下 `clean/*.npy`、`cluttered/*.npy`，分别为干净、有杂波的二维 B-scan，两个域独立采样 | Adam，200 轮，1e−3 线性降至 0。判别器输入的 H、W 至少 64。 |
| `interpolate` | 每份 `*.npz` 包含同一场景连续三条干净测线 `left,middle,right`，均为二维数组 | 载入 Gc 和 UCAD 合成带杂波的训练三元组，用两侧预测中间。Vimeo-90K 初始化、AdamW、120 轮，包含翻转、序列反转及旋转增强。插值预训练学习率默认 1e−4，论文未指定。 |
| `invert` | 每份 `*.npz` 包含稠密去杂波体 `volume`、已配准的整数类别体 `labels`，均为 `[D,H,W]` | 初始 1e−4，每 20 轮乘 0.1，验证集连续 30 轮未改善则早停。实现采用 Adam，以四头平均验证交叉熵选模。 |
| `joint` | 每份 `*.npz` 包含实测带杂波稠密体 `dense`、类别体 `labels`。训练目录另含 GAN 两域的二维样本，验证目录只需体样本 | 从仿真阶段权重初始化，插值、去杂波、反演解码端为 1e−4，反演编码端为 1e−5。训练时只将奇数编号的测线送入前向，扣留的中间测线提供插值监督。 |

训练数组需事先用统一标定转换为浮点图像幅度，VGG 路径采用 ImageNet RGB 归一化。类别 ID 取 `0..K-1`。`joint` 的稠密训练块含奇数条测线，`invert` 可使用偶数或奇数。按完整场景划分训练和验证，同一体的相邻测线留在同一划分。

下列路径是数据和权重的位置示例。后两阶段的轮数是示例预算，论文没有给出上限。

```powershell
python train.py gan --train data/gan/train --vgg16 weights/vgg16-397923af.pth --out runs/gan --device cuda
python train.py interpolate --train data/interp/train --init runs/gan/last.pt --vimeo weights/vimeo_interpolator.pt --out runs/interp --device cuda
python train.py invert --train data/inv/train --val data/inv/val --init runs/interp/last.pt --out runs/inv --epochs 150 --device cuda
python train.py joint --train data/field/train --val data/field/val --init runs/inv/best.pt --vgg16 weights/vgg16-397923af.pth --out runs/field --epochs 30 --device cuda
```

`--vgg16` 接受 torchvision 标准 ImageNet VGG-16 权重，省略时使用 torchvision 官方权重加载器。`--vimeo` 接受与本插值器同构、已在 Vimeo-90K 训练的 state_dict，逐键严格加载。论文未标明该 checkpoint 的版本，目前没有作者对应权重，也未核实 EMA-VFI 发布权重与本模型兼容。可显式传入 `--scratch-interpolator` 开展随机初始化对照。每阶段保存可继续下一阶段或推理的 `last.pt`；有验证集时另存 `best.pt`。

## 验证和推理

```powershell
# 在克隆后的仓库根目录运行。第二条命令需要自备含 noisy_data 的 MAT 样本。
python smoke_test.py
python smoke_test.py --device cuda --mat path/to/sample.mat
```

在本地 MAT 样本上按已有可视化约定将最后一轴作为测线轴，选择索引 0、2、…、14，统一按 `(x+9)/18` 标定。默认宽度模型在 CUDA 上输出 `[1,3,15,128,128]`；四个头尺寸一致，类别概率和为 1，插值体中的采集测线逐值一致。另在 CPU 检查了非整除尺寸。缩窄通道后实测了三个预训练步骤和一次全参数联合更新，包括 Gn/Gc、Dn/Dc、UCAD、插值器、编码器、解码器和四个监督头。默认自检用随机 VGG 特征检查梯度，传入 `--vgg16` 可用本地 ImageNet 权重核验。以上结果只验证结构和接口。

另用默认通道宽度和两份 `[1,3,31,34]` 合成输入验证了批量与逐例推理一致，反演损失能回传到 BSA 查询投影、RefineNet、UCAD、Gn、ASPP、CBAM 及四个监督头。四个训练命令也用小通道模型、临时测试权重和合成数据依次执行一轮，核验了各阶段 checkpoint 的保存和严格加载。推理命令已核验非末轴测线的换轴、输出测线坐标和介电常数查表。

有训练好的 checkpoint 后可运行 [infer.py](infer.py)。输出包含类别概率、类别 ID、测线坐标（原数组下标单位），空间轴按 `[测线,H,W]` 排列。传入与训练类别顺序一致的 `--permittivities` 后，也会写入各体素的物理介电常数。

```powershell
python infer.py runs/field/best.pt path/to/sample.mat prediction.npz --line-axis 2 --lines 0:15:2 --amplitude-range -9 9 --device cuda
```

本地 3DInvNet 的 `mask2/mask` 保存连续介电常数；实测 1 号样本包含 4 和约 18.7792 两个值。将它用于监督训练前，需要有物理依据的类别对应关系。本次未获得论文煤层仿真和实测样本的原始划分、作者权重，也未进行全量训练或复核论文表 V–VII 的精度。
