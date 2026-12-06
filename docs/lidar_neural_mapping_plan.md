# G1 Mid-360 神经网络建图开发计划

目标：在本仓库现有 AME-2 / ACP 仿真闭环上，补齐 Livox Mid-360 单帧神经建图的训练与评测，并用仿真验证替换官方预训练权重 `ame2/ame2/NN_models/g1LivoxMapping_perframe.pt` 之后，学生策略仍能在地形上完成目标到达。

官方建图训练代码尚未随仓库发布（README 计划为 2026 年 12 月下旬）。本计划根据已开源的推理代码、内置 TorchScript 权重，以及 AME-2、ACP、稀疏三维穿越三篇论文整理，作为仓库内的实施依据。

## 1. 依据

| 来源 | 传感器与场景 | 建图方法 | 在本仓库中的位置 |
|---|---|---|---|
| AME-2，[arXiv:2601.08485](https://arxiv.org/abs/2601.08485) | ANYmal-D / TRON1，深度相机，局部网格 51×31 或 31×31，分辨率 4 cm | 轻量 U-Net 与门控残差回归，输出高程和对数方差；损失为 β-NLL（β=0.5），并按批内总变差加权。全局地图用 Probabilistic Winner-Take-All 融合 | 系统结构、滚动全局图、概率胜者通吃融合（`BatchedGlobalProbWinnerPipeline`）、教师—学生蒸馏 |
| ACP，[arXiv:2610.31608](https://arxiv.org/abs/2610.31608) | Unitree G1，头戴 Livox Mid-360，局部网格 201×101，分辨率 3 cm | 每格三选一：保留测量值、邻域均值、置空。交叉熵训练，用模式概率分歧作为不确定度。融合时保护悬空结构（梯档）不被近处地面擦除 | 本仓库雷达建图的直接原型。README 说明该雷达图支撑 ACP |
| 稀疏三维穿越，[arXiv:2608.29769](https://arxiv.org/abs/2608.29769) | 人形头部雷达，细杆与稀疏结构 | 光束发散造成的混合像素、距离噪声、深度跳变丢点、外参抖动和整帧冻结。训练期用轻量 Warp 噪声，验证期用多射线模型 | 用来填上 `mid360_lidar.py` 里尚未实现的 `add_noise()` |

选型结论：

- 单帧网络加里程计融合，优于端到端时序记忆。AME-2 第 VII-C 节里，600 万参数的循环建图训练更慢，并在未见高台上把地面补成平地。单帧网络只做滤波和补洞，时序一致性交给显式融合。
- 雷达从连续回归改为三模式分类。Mid-360 每帧约 2 万点、360° 非重复扫描，细杆和台阶边缘不能被回归平滑掉。三模式只做“信原值 / 用邻域稳健均值 / 保持未知”，不确定度来自模式分歧。
- 融合不用卡尔曼式方差累乘。重复看到同一遮挡区时，贝叶斯更新会把方差收成虚假自信。有效方差有下界，再按精度随机覆盖，遮挡区不会越融越自信，高置信新观测仍能改写地图。

## 2. 仓库里已经具备的部分

推理闭环、全局融合、策略观测和录制可视化已经可用。缺的是单帧模型的训练数据与训练代码，以及雷达测距伪影。

### 2.1 雷达仿真

`ame2/ame2/sensors/mid360_lidar.py`：

- `mid360_raydirs.npy` 为 800000 条真实扫描顺序的单位方向。实测俯仰约 -7.21° 到 +52.16°，方位 ±180°。10 Hz 更新时随机截取连续 20000 条。
- 传感器挂在 `mid360_link`，倒挂（roll = π）再叠加标定俯仰残差。最大距离 6 m。
- 学生配置打开连杆包围盒自遮挡和 0.5 m 近距丢弃。
- `add_noise()` 调用 `ame2.mapping.lidar_noise_model`。`enable_noise` 默认为关，关闭时原样返回命中点。

### 2.2 内置单帧模型

`ame2/ame2/NN_models/g1LivoxMapping_perframe.pt` 是 TorchScript。解包后的 `ReconstructionNet` 共 35395 个参数：

- 输入 `(B, 1, 201, 101)`。网格 x ∈ [-3, 3] m、y ∈ [-1.5, 1.5] m、分辨率 0.03 m。原点是雷达位置，水平轴对齐机身偏航。同格取最大高度，空格为 -3，有效高度截断到 [-3, 2]。
- 全分辨率空洞卷积，感受野 41×41（约 1.23 m），无下采样、无 BatchNorm：
  1. `Conv 1→16 k5`、`Conv 16→16 k5`，ReLU，记为 skip。
  2. `Conv 16→16 k3 dilation 2` 两层，再 `dilation 4` 两层，ReLU，记为 ctx。
  3. `cat(ctx, skip)` 后两层 `Conv k5`，再 `Conv 16→3 k1` 得到三模式 logits。
- 三个候选不另学参数：
  - 模式 0：原始测量。
  - 模式 1：3×3 截尾均值。至少 3 个有效邻格，且邻域极差不超过 0.30 m，否则该候选为 -3。
  - 模式 2：整格 -3。
- `softmax(logits / 0.1)` 的分歧给出方差，`logv = log(var)`。输出高程取 `argmax` 对应的候选，不是混合均值。
- 本机 RTX 4090 D 上 batch 64 前向约 14 ms。稀疏平面上的空洞会被邻域均值填上；孤立尖刺会被判成空洞。

`LivoxNeuralMapSensor` 以 10 Hz 把扫描撒进上述网格，按 2 的幂次分块调用该模型，把空洞预测的标准差改成 2.7，再写入每环境 6 m × 6 m、分辨率 0.03 m 的世界对齐滚动图。策略每步按机身位姿最近邻查询 26×15、分辨率 0.08 m 的局部图。观测为 `(E, 26, 15, 4)`，通道是机体系 x、y、加 0.74 m 并截断到 [-2, 2] 的高度，以及 `0.5 * log(clip(var, 0.01, 2)) + 0.5`。

悬空保护在 `LivoxGlobalProbWinnerPipeline`：已有高置信表面明显高于新点、且新点相对雷达的俯角过陡时，不覆盖。部署侧常用 `overwrite_drop_m = 0.15`；当前学生训练配置是 0。

录制与渲染：`play.py --record_nmap`、`neural_map_recorder.py`、`render_neural_map.py`。

## 3. 实施阶段

### 阶段 0：环境与官方基线

不改动已有的 `isaaclab231`。从它克隆出 `ame2-mapping`，在克隆环境里卸载 site-packages 中的 `rsl-rl-lib`，再对本仓库执行：

```bash
python -m pip install --no-deps -e rsl_rl
python -m pip install --no-deps -e ame2
```

然后用官方建图权重和学生 checkpoint 做 headless 冒烟：

```bash
python scripts/rsl_rl/play.py --headless \
  --task Ame2-G1-Gaze-Student-Play \
  --checkpoint ../modelzoo/g1_gaze_student_16000env_1000it/model_999.pt \
  --num_envs 4 --video_length 120 \
  --terrain <name> --difficulty <d> \
  --record_nmap <out.npz>
```

地形至少覆盖 play 默认的 `stones`，以及一种台阶或攀爬（`stair_up` 或 `climb_up`）。用录制的 npz 计算已观测格子的中位误差和 5 cm 内占比，并用 `render_neural_map.py` 渲染对照视频。这一阶段只确认闭环能跑、并留下官方模型的对照数字，不训练新网络。

执行记录见本文第 6 节，随阶段 0 完成更新。

### 阶段 1：合成数据与雷达噪声

新增 `ame2/ame2/mapping/` 与 `ame2/scripts/neural_mapping/`，不走 PhysX 步进。用 Warp 对静态三角网格批量射线投射，在线生成训练样本。

训练网格六类，拼成大网格后采样：

1. `ame2/ame2/tasks/custom_terrains.py` 里比例非零的运动地形，难度 0.1 到 1.0。
2. 随机堆叠、可倾斜的箱体。
3. 多尺度随机高度场。
4. 悬空箱体和直径约 3–10 cm 的细杆，杆下有地面。
5. 靠在箱体上的斜梯。
6. 平地与高墙、立柱，用来抑制平地误报空洞和墙边误平滑。

留出 `test_1`、`test_2`、`pit`、`peak`，以及独立随机种子的梯子和碎石，不进入训练网格。

采样：随机雷达高度为局部地面以上 0.65–1.55 m，偏航全向，俯仰和横滚各 ±25°，再加小幅外参扰动。每个样本从 `mid360_raydirs.npy` 截取 20000 条射线，可再随机抽稀。自遮挡和 0.5 m 近距丢弃与在线传感器一致。真值是同一 201×101 网格上、相对雷达高度的垂直向下射线，无命中为无效。悬空结构只保留雷达上方有限高度内的最高可接触表面。

噪声模型同时回填 `add_noise()`，训练和闭环共用，强度可关：

1. 沿射线的距离高斯噪声，标准差约 1.5–3 cm，可随距离略增，并加小角度抖动。
2. 扫描顺序上相邻射线深度跳变超过约 0.15 m 时，以一定概率混合远近距离或丢点。
3. 约 0.5%–2% 的飞点。
4. 随机扇区或边界缺失。

噪声强度按样本随机，并保留一部分干净样本，避免模型只适应某一种噪声。

执行记录见本文第 7 节。

### 阶段 2：网络、标签与导出

主模型复刻第 2.2 节的 `ReconstructionNet`，使 `LivoxNeuralMapSensor` 不用改调用方式。训练前向返回 logits；导出模块返回 `(mean, logv)`。可用同量级的通道数或显式候选通道做对照，不作为第一版默认。

对照基线是 AME-2 的门控残差 U-Net 加 β-NLL，用来确认稀疏雷达上三模式分类是否更好。

标签：容差初值 5 cm，平局时优先保留原始测量（保护台阶和细杆）。真值无效，或测量与截尾均值都偏离真值超过容差，标为模式 2。测量有效且不差于截尾均值，标为模式 0。其余标为模式 1。

损失：

- 空洞像素通常占大多数，使用类别加权或 Focal 交叉熵，并提高“有测量但应判空洞”的权重。
- 按真值梯度提高台阶、石墩、杆件和悬崖边缘的权重。
- 主干收敛后，在验证集上只标定温度，使分歧方差的尺度接近真实误差。官方温度为 0.1，作为初始值而不是固定结论。

单卡 RTX 4090 D、在线采样、AdamW、bf16。模型只有约 3.5 万参数，以数十万步为收敛检查点，而不是事先定死步数。

导出用 `torch.jit.script` 再 freeze。在 batch 为 1、2、4、8、64、512、2048 时核对 eager 与脚本输出，避免 `LivoxNeuralMapSensor` 的 2 次幂 padding 触发 CUDA 对齐错误。

执行记录见本文第 8 节。

### 阶段 3：仿真验证

1. 单帧。在未见网格上对比自研权重和官方 `.pt`：三模式混淆矩阵，非空预测的 MAE、中位误差、5 cm 内占比和覆盖率，飞点剔除率，边缘召回，以及不确定度与绝对误差的相关性。
2. 时序融合。把自研 `.pt` 填进 `jit_model_path`，用 `play.py --fly` 飞越地形，去掉摔倒对建图的影响；用 `--return_home` 看原路返回时地图是否被擦掉。对照 `overwrite_drop_m` 为 0 和 0.15。用 `render_neural_map.py` 出 `stair_up`、`climb_up`、`stones`、`boxes`、`gap`、`beam`、`test_1`、`test_2` 的视频。
3. 闭环。先不重训策略，只替换建图权重，在 12 类训练地形和 `test_1`、`test_2` 上比较到达率（水平距离小于 0.5 m）、早停和平均地形等级，噪声开关各测一次。若零样本可用，再在 `Ame2-G1-Gaze-Student` 上用自研图和雷达噪声做蒸馏加 RL。单卡 24 GB 时环境数从 4096 起，`inference_chunk` 用 1024 或 512，并保持 debug 缓冲关闭。对照 `modelzoo/README.md` 中学生运行的到达率（EMA 约 0.70，12 类地形平均约 0.77）。

## 4. 建议目录

```text
ame2/ame2/mapping/
  terrains_gen.py
  warp_lidar_sampler.py
  lidar_noise_model.py
  recon_net.py
  label_and_loss.py
  metrics.py
ame2/scripts/neural_mapping/
  train_mapping.py
  eval_single_frame.py
  eval_closed_loop.py
```

`mid360_lidar.add_noise()` 调用同一噪声实现。`LivoxNeuralMapSensor` 继续通过 `jit_model_path` 切换权重。

## 5. 实现时不能改错的约定

- 单帧网格的 xy 和高度都相对雷达原点，水平轴是机身偏航。融合进全局图之后，查询才换成机身位姿并减掉机身高度，观测里再加 0.74 m。训练样本必须用雷达坐标系。
- 空洞哨兵是 -3。推理里 `x > -2.9` 才算有效测量；传感器把 `pred <= -2.9` 的方差改成 `void_std`；融合器用 `mu > -2.5` 才写入。输出值域保持 [-3, 2]。
- TorchScript 不要绑定固定 batch。导出后覆盖第 3 节列出的 batch。
- 学生在线推理不要打开 `keep_debug_buffers` 或 `keep_world_ray_buffers`。

## 6. 阶段 0 执行记录

状态：完成。没有训练新网络。建图权重仍是 `ame2/ame2/NN_models/g1LivoxMapping_perframe.pt`，策略是 `modelzoo/g1_gaze_student_16000env_1000it/model_999.pt`。

### 环境

环境名 `ame2-mapping`，Python 为 `/home/leju/miniconda3/envs/ame2-mapping/bin/python`。`conda create --clone` 会向 conda-forge 拉包，这台机器连不上，所以用 `cp -a` 从 `isaaclab231` 整目录复制，再把克隆环境里写死的前缀改到新路径。两个环境的文件不是硬链接。

`isaaclab231` 没有改动：`rsl-rl-lib` 仍是 site-packages 里的 3.1.2。只在 `ame2-mapping` 里卸载了这份包，再对本仓库执行：

```bash
/home/leju/miniconda3/envs/ame2-mapping/bin/python -m pip install --no-deps -e rsl_rl
/home/leju/miniconda3/envs/ame2-mapping/bin/python -m pip install --no-deps -e ame2
```

装上的是本仓库 `rsl-rl-lib` 5.0.0 和 `ame2` 0.1.0。

`isaaclab231` 里的 Isaac Lab 是 2.3.1，没有 `isaaclab.sim.utils.stage`，学生任务导不进。仓库和 `container/Dockerfile` 按 Isaac Lab 2.3.2 写。只在 `ame2-mapping` 里把 `isaaclab`、`isaaclab_assets`、`isaaclab_tasks`、`isaaclab_rl`、`isaaclab_contrib` 换成官方 tag `v2.3.2`（`37ddf626871758333d6ed89cf64ad702aef127d0`）。headless experience 和 2.3.1 只有版本号不同，克隆环境里改成了 2.3.2。Isaac Sim 仍是 5.1。

### 启动命令

在 `ame2/` 下执行。两次都是 `--num_envs 4 --video_length 120 --difficulty 0.93`，headless，录 env 0。

```bash
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES
cd ame2
/home/leju/miniconda3/envs/ame2-mapping/bin/python -u scripts/rsl_rl/play.py --headless \
  --task Ame2-G1-Gaze-Student-Play \
  --checkpoint ../modelzoo/g1_gaze_student_16000env_1000it/model_999.pt \
  --num_envs 4 --video_length 120 \
  --terrain stones --difficulty 0.93 \
  --record_nmap /run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase0_stones.npz

/home/leju/miniconda3/envs/ame2-mapping/bin/python -u scripts/rsl_rl/play.py --headless \
  --task Ame2-G1-Gaze-Student-Play \
  --checkpoint ../modelzoo/g1_gaze_student_16000env_1000it/model_999.pt \
  --num_envs 4 --video_length 120 \
  --terrain stair_up --difficulty 0.93 \
  --record_nmap /run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase0_stair_up.npz
```

`stones` 的难度 0.93 与 play 配置的默认值相同。`stair_up` 用同一难度，最大台阶高度 0.27 m，对应台阶约 0.25 m。两次都正常退出。

### 指标

录制器每 2 个仿真步记一帧，共 60 帧，时长 2.4 s（`dt = 0.04` s）。已观测格子与 `render_neural_map.py` 相同：`sqrt(var) < 2.5`，并且向下射线打到地形。误差是估计高度和射线真值的绝对值，世界系 z，单位米。下表把全部帧的已观测格子合在一起。

| 地形 | 格子数 | 中位误差 | 5 cm 内占比 | 平均误差 | 90 分位 |
| --- | --- | --- | --- | --- | --- |
| stones | 50484 | 0.03 cm | 74.9% | 8.18 cm | 26.8 cm |
| stair_up | 92664 | 0.00 cm | 83.5% | 3.81 cm | 18.7 cm |

中位数接近 0，是因为多数已观测格子和射线真值重合。平均误差和 90 分位被台阶边缘、空洞补全和尚未收敛的格子拉高。最后一帧单独算：stones 1139 格，中位 0.04 cm，5 cm 内 77.3%；stair_up 1651 格，中位 0.00 cm，5 cm 内 83.4%。

### 录制文件

npz 和对照视频不进 git。

- stones npz：`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase0_stones.npz`
- stones 日志：`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase0_stones.log`
- stones 视频：`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase0_stones.mp4`
- stair_up npz：`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase0_stair_up.npz`
- stair_up 日志：`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase0_stair_up.log`
- stair_up 视频：`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase0_stair_up.mp4`

视频由下面的命令生成：

```bash
python scripts/rsl_rl/render_neural_map.py <npz> --out <mp4> --title "<terrain> difficulty 0.93" --workers 4

## 7. 阶段 1 执行记录

状态：完成。没有训练网络，没有改 `LivoxNeuralMapSensor` 的调用方式，也没有打开在线噪声。`Mid360RayCasterCfg.enable_noise` 默认仍是 `False`，`add_noise()` 在关闭时原样返回命中点。

### 新增文件

- `ame2/ame2/mapping/terrains_gen.py`：离线拼静态三角网格。不启动 Isaac Sim，也不做 PhysX 步进。
- `ame2/ame2/mapping/warp_lidar_sampler.py`：Warp 射线、201×101 测量网格和垂直真值。
- `ame2/ame2/mapping/lidar_noise_model.py`：训练和 `mid360_lidar.add_noise()` 共用的噪声。
- `ame2/scripts/neural_mapping/test_phase1.py`、`preview_samples.py`、`offline_imports.py`。

`mapping/__init__.py` 不导入子模块，避免在线传感器在懒加载噪声时把地形生成带进来。

### 网格

训练网格六类：

1. `AME2_TERRAINS_CFG_G1` 里比例非零的 12 种运动地形：`rough`、`stair_down`、`stair_up`、`boxes`、`obstacles`、`climb_up`、`climb_down`、`consecutive`、`gap`、`pallets`、`beam`、`stones`。默认难度 `(0.1, 0.4, 0.7, 1.0)`。难度 0.5 时 12 种都能生成网格。
2. 随机堆叠、可倾斜的箱体。
3. 多尺度随机高度场。
4. 悬空箱体，以及直径约 3–10 cm 的细杆，杆下有地面。
5. 靠在箱体上的斜梯。
6. 平地、高墙和立柱。

留出集是另一张 Warp 网格，不是同一张网格上的标记。包含 `test_1`、`test_2`、`pit`、`peak`，以及种子 `seed + 1000003` 的梯子和碎石。留出瓦片在 y 方向再平移 400 m。检查用的一小套库（`rough` 难度 0.5，加五类程序化地形，留出集开着）得到训练网格 29939 顶点、58792 面，留出网格 22288 顶点、36404 面，两组顶点的 y 间隔 388 m，大于射线量程 6 m。

### 采样和噪声

射线表按 Mid-360 自身坐标系存放，+z 朝向传感器顶部，视场大约在 -7° 到 +52°。离线采样先做 `Rx(π)`，让射线朝向地面，对应实机倒挂。不额外叠加 USD 关节的俯仰补偿，因为这些射线没有挂在 `mid360_link` 上。每个样本取 20000 条连续射线，约 30% 的样本再把扫描顺序上的奇数射线丢掉。

雷达高度是局部表面以上 0.65–1.55 m，偏航全向，俯仰和横滚各 ±25°，位置再扰动 ±2 cm，姿态再扰动 ±1.5°。测量网格只用机体偏航，不用这份额外扰动。真值是同一网格上的垂直向下射线，起点在雷达上方 0.9 m，所以更高的顶棚不会被记成地面。无命中是 NaN，不是测量用的空洞哨兵 -3。

自遮挡没有 G1 的 USD，用机体偏航下的直立躯干盒近似：中心在雷达后方 2 cm、离地 0.36 m，半长 `(0.14, 0.16, 0.22)` m。头部支杆落在 0.5 m 近距丢弃里面。顺序和在线传感器一致：先射线，再噪声，再近距和遮挡。

噪声按样本抽样。约 15% 的样本保持干净。打开时：距离标准差 1.5–3 cm 并随距离略增，角度抖动 0.001–0.004 rad；相邻射线距离跳变超过 0.15 m 时混合或丢点；飞点比例 0.5%–2%；50% 的样本丢一个方位扇区，其余丢扫描顺序上 2%–8% 的两端。

### 检查

在 `ame2/` 下执行，解释器是 `/home/leju/miniconda3/envs/ame2-mapping/bin/python`。

```bash
python -u scripts/neural_mapping/test_phase1.py
python -u scripts/neural_mapping/preview_samples.py
```

`test_phase1.py` 通过。记录到的数字：

- 水平面，雷达高度 1 m。偏航 0 和 1.2 rad、其中一帧俯仰 20°，真值相对高度的最大绝对误差是 0 m。
- 悬空：射线起点下方没有箱体时，格心真值 -1.000 m；箱顶落在雷达上方 0.5 m 时，格心真值 +0.500 m。
- 干净样本上，测量和真值同时有效的 14324 格，绝对误差中位数约 0，90 分位 0.61 cm。
- 同一批命中加上噪声后，距离标准差抽到约 1.8–2.4 cm。仍同时有效的射线上，位移中位数 2.3 cm，90 分位 7.4 cm；43142 条有效射线里有 4826 条被丢掉。

预览图是 `stair_up`、悬空杆、斜梯和高度场各一帧，上排是稀疏扫描，下排是垂直真值：

`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase1_preview.png`

对应 npz 不进 git：`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase1_preview.npz`。

这一阶段没有重跑 Isaac Sim。在线闭环仍用阶段 0 的官方权重。

## 8. 阶段 2 执行记录

状态：完成。没有改 `LivoxNeuralMapSensor` 的调用方式，默认权重仍是官方 `g1LivoxMapping_perframe.pt`。自研脚本写在 `ame2/ame2/NN_models/g1LivoxMapping_perframe_phase2.pt`，留到阶段 3 再换上去。没有重跑 Isaac Sim。

### 网络

`ReconstructionNet` 按第 2.2 节复刻，参数量 35395。训练前向返回三模式 logits。`ExportReconstruction` 返回 `(mean, logv)`：高度是 argmax 对应的候选，不是混合均值；`logv` 是 `softmax(logits / T)` 下三个候选的混合方差再取对数。截尾均值与官方脚本一致：3×3 去掉最大和最小，至少 3 个有效格，且极差不超过 0.30 m，否则该候选为 -3。

对照网络是门控残差 U-Net，28146 个参数，直接回归高度和对数方差，损失是 β-NLL（β=0.5），再乘真值梯度权重。它不进入传感器。

### 训练

在 `ame2/` 下，解释器 `/home/leju/miniconda3/envs/ame2-mapping/bin/python`：

```bash
python -u scripts/neural_mapping/test_phase2.py
python -u scripts/neural_mapping/train_mapping.py --steps 8000 --batch 8 --arch both
```

`test_phase2.py` 通过。训练网格是全部比例非零的运动地形，难度 0.1、0.4、0.7、1.0，再加五类程序化地形，共 53 块、223100 顶点。留出网格另算。优化器 AdamW，学习率 1e-3，权重衰减 1e-4，CUDA bf16。每个 step 在线抽 8 帧。留出验证集固定 16 帧。

标签容差 5 cm。真值梯度大的格子权重大；有测量但应判空洞的格子，权重大于“保留原始测量”。约 2000 步之后，三模式模型在留出集上的覆盖率不再上升，所以没有再跑到数十万步。保留的是覆盖率最高的那一步（第 7400 步）。

温度在留出集上从 0.02 搜到 3.2。最低分落在网格端点 0.020。非空预测的误差中位数约 0.5 cm，而方差有 1e-4 的下限，标准差下不去 1 cm，所以不确定度还贴在这个地板上，和误差的相关性只有 0.08。官方温度 0.1 仍是参照，不是这次数值搜索的结果。

### 留出集数字

同一批 16 帧。覆盖率是真值有效的格子里，预测与真值相差不超过 5 cm 的比例；预测成空洞算没覆盖。复制测量是把原始测量留下、空洞仍为空洞。

| 模型 | 5 cm 覆盖率 | 非空预测中位数 | 非空预测 5 cm 内 | 边缘召回 |
| --- | --- | --- | --- | --- |
| 复制测量 | 17.4% | 0.77 cm | 90.9% | — |
| 三模式（第 7400 步） | 26.8% | 0.51 cm | 96.3% | 3.4% |
| 门控 U-Net（第 6000 步） | 43.6% | 6.17 cm | 43.6% | 6.1% |

三模式模型还记下：模式准确率 93.3%（模式 0/1/2 召回 82.4% / 70.4% / 98.5%），有测量但应判空洞的格子剔除 76.7%，补上的空洞里 95.6% 落在真值 5 cm 内。非空预测的平均误差 1.96 cm，90 分位 2.39 cm。

U-Net 能填更多空洞，所以覆盖率更高，但非空预测的中位数是 6.2 cm、90 分位 43 cm，损失在正负之间晃。它几乎给每个格子都出一个高度，没有“保持未知”。在这批稀疏雷达上，三模式分类的高度更干净。边缘召回两者都低：台阶两侧极差超过 0.30 m 时截尾均值会被丢掉，没有直接命中的边缘格子三个候选里没有一个靠近真值。

### 导出

`torch.jit.script` 之后再 `freeze`。batch 1、2、4、8、64、512、2048 上，高度最大绝对误差不超过 1.2e-7，对数方差不超过 8.9e-4。另外核对了 batch 3，确认没有把 batch 写死。传感器加载时还会再 freeze 一次；脚本本身不绑固定 batch。

预览是留出集上的四帧，上排测量，中排真值，下排三模式预测：

`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase2_preview.png`

训练日志不进 git：`/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts/phase2_train.json`。

```
