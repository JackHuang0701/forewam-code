# ForeWAM Training

Wan2.1-T2V-1.3B + 单层 ActionDiT + image-only LaWAM 离线监督的训练代码。
保留 `fastwam` Python 包名以兼容已有配置和权重。许可证见 LICENSE。

## 训练配置

| 参数 | 参考设置 |
|---|---|
| Video backbone | Wan2.1-T2V-1.3B，30 层 |
| ActionDiT | 1 层，映射到 video block 29 |
| Dynamics tokens | 16，CRFD，无 readability tokens |
| Action attention | future-video K/V，端到端梯度 |
| Teacher | LaWAM，image-only，离线缓存，32 维 LA |
| 损失 | action weight 1.0，LaWAM MSE weight 1.0 |
| 数据 | LIBERO spatial / object / goal / 10，双相机 224 |
| 训练 | 2 节点 × 8 GPU，ZeRO-1，FP32 |
| Batch | 每卡 4，累积 2，global batch 128 |
| 优化 | lr 1e-4，cosine，weight decay 0.01，20 epochs |
| 其他 | seed 42，num_workers 0，每 2000 step 保存 |

完整配置见 `configs/forewam.yaml`。配置来自已有 ForeWAM 实验；
初始加载开关设置为从 Wan 和预处理后的 ActionDiT 开始全新训练。

## 1. 安装

使用 Linux、Python 3.10、CUDA GPU；在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

两节点使用相同环境，并将代码、数据和缓存放在相同路径。

## 2. 准备数据与归一化统计

```text
checkpoints/dataset_stats.json
data/libero/libero_spatial_no_noops_lerobot/{meta,data,videos}/
data/libero/libero_object_no_noops_lerobot/{meta,data,videos}/
data/libero/libero_goal_no_noops_lerobot/{meta,data,videos}/
data/libero/libero_10_no_noops_lerobot/{meta,data,videos}/
```

数据和权重不包含在代码中。需使用相同预处理版本的 LIBERO 数据。
参考训练使用的 `dataset_stats.json` SHA-256 为：

```text
a698ad383a1ff1f8b5c3af18b4684e9b96e036b30a4fea23edd386f2ab241f6e
```

修改数据路径时，通过 Hydra 覆盖 `data.train.dataset_dirs`；预处理与训练必须一致。

## 3. 准备 ActionDiT 和文本缓存

Wan2.1 模型由 loader 获取，需要网络或预先准备模型缓存：

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/forewam.yaml \
  --output checkpoints/ActionDiT_interp_Wan21_action1_last.pt \
  --device cuda --dtype float32
python scripts/precompute_text_embeds.py --config-name forewam
```

## 4. 准备 LaWAM 离线监督缓存

提供原 LaWAM 教师源码、checkpoint、YAML 及其运行依赖，然后执行：

```bash
python scripts/precompute_lawam_la_cache.py \
  --cache-root ./data/lawam_cache \
  --lam-root /path/to/LaWAM \
  --lam-checkpoint /path/to/lawam_teacher.pt \
  --lam-yaml /path/to/lawam_teacher.yaml \
  --teacher-input-mode image_only --teacher-camera-key image
```

教师源码和权重需另行提供；当前代码包没有提供原实验教师的公开下载与校验信息。
严格复现原实验需要同一教师及相同统计文件。缓存生成和训练的数据、采样设置须一致。
如果复用迁移前的缓存，同时设置
`data.train.lawam_cache_original_dataset_root` 和
`data.train.lawam_cache_current_dataset_root`，不要跳过缓存 manifest 校验。

## 5. 启动训练

在两台各有 8 张 GPU 的机器分别执行。两端使用相同的 `MASTER_ADDR`、
`MASTER_PORT` 和 `RUN_DIR`；地址换成节点 0 可被节点 1 访问的地址：

```bash
# 节点 0
MASTER_ADDR=10.0.0.1 NODE_RANK=0 RUN_DIR=./runs/forewam_reproduce \
  bash scripts/train.sh

# 节点 1
MASTER_ADDR=10.0.0.1 NODE_RANK=1 RUN_DIR=./runs/forewam_reproduce \
  bash scripts/train.sh
```

单步检查时，两节点都在命令末尾加 `max_steps=1 save_every=1`，使用单独的输出目录。
正式训练使用新的输出目录。脚本检查 world size=16 和 global batch=128。
需要完整续训时，传 `resume=/path/to/state_directory`，目录须包含
`trainer_state.json`；weights-only `.pt` 不包含完整优化器状态。

## 检查状态

```bash
pip install hydra-core==1.3.2 tomli
python scripts/check_release.py
```

已通过 Python 语法和配置解析检查。此整理版本尚未执行 GPU 单步训练或完整训练；
上述检查不代表训练结果已复现。
