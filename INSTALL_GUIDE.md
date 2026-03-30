# GT-3WCE 项目安装和使用指南

## 📦 项目下载

你已经获得完整的项目文件夹：`GT3WCE_Project/`

## 🔧 环境要求

### 硬件要求
- **GPU**: NVIDIA RTX 4060 Laptop (8GB) ✓
- **内存**: 16GB ✓
- **存储**: 至少5GB可用空间

### 软件要求
- **操作系统**: Windows 10/11, Linux (Ubuntu 20.04+)
- **Python**: 3.10
- **CUDA**: 11.8+ 或 12.0+
- **驱动**: NVIDIA Driver 520+

## 📥 安装步骤（详细）

### 步骤1：安装Anaconda/Miniconda

如果还没有安装Conda：

**Windows**:
1. 下载 [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
2. 运行安装程序
3. 重启命令行

**Linux**:
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
```

### 步骤2：创建虚拟环境

```bash
# 创建Python 3.10环境
conda create -n gt3wce python=3.10 -y

# 激活环境
conda activate gt3wce
```

### 步骤3：检查CUDA版本

```bash
# 查看CUDA版本
nvcc --version

# 或
nvidia-smi
```

**记下你的CUDA版本**（例如：11.8 或 12.1）

### 步骤4：安装依赖

#### 方案A：标准安装（推荐）

```bash
cd GT3WCE_Project

# 安装基础依赖
pip install numpy scipy pandas scikit-learn matplotlib seaborn tqdm

# 安装CuPy（根据你的CUDA版本）
# CUDA 11.x
pip install cupy-cuda11x

# 或 CUDA 12.x
pip install cupy-cuda12x

# 安装其他依赖
pip install ucimlrepo h5py joblib memory_profiler psutil pyyaml tabulate
```

#### 方案B：使用requirements.txt

```bash
cd GT3WCE_Project

# 编辑requirements.txt，确保CuPy版本正确
# 然后安装
pip install -r requirements.txt
```

#### 方案C：使用RAPIDS（可选，最佳性能）

```bash
# 创建新环境
conda create -n gt3wce_rapids python=3.10

# 激活
conda activate gt3wce_rapids

# 安装RAPIDS cuML
conda install -c rapidsai -c conda-forge -c nvidia \
    cuml=23.10 python=3.10 cudatoolkit=11.8

# 安装其他依赖
cd GT3WCE_Project
pip install -r requirements.txt
```

### 步骤5：验证安装

```bash
# 进入项目目录
cd GT3WCE_Project

# 运行快速测试
python quick_start.py
```

**期望输出**：
```
Testing imports...
✓ NumPy
✓ Scikit-learn
✓ CuPy - GPU: NVIDIA GeForce RTX 4060 Laptop GPU
✓ Project modules

Run quick test? (y/n): y

[运行Iris数据集测试...]
✓ Quick test passed!
```

## 🚀 开始使用

### 第一次运行（快速测试）

```bash
# 确保在项目目录
cd GT3WCE_Project

# 编辑config.py，设置调试模式
# 打开config.py，修改：
# DEBUG_CONFIG = {
#     'small_test': True,  # 只运行Iris
#     'skip_baselines': False,
# }

# 运行
python main.py
```

**预计时间**：5-10分钟  
**输出**：`results/tables/results_*.csv`

### 完整实验运行

```bash
# 编辑config.py，关闭调试模式
# DEBUG_CONFIG = {
#     'small_test': False,
#     'skip_baselines': False,
# }

# 运行
python main.py

# 或后台运行（Linux）
nohup python main.py > experiment.log 2>&1 &
```

**预计时间**：2-3小时  
**输出**：完整的实验结果表格和LaTeX文件

## 📝 PyCharm配置（推荐）

### 1. 打开项目

1. 启动PyCharm
2. File → Open
3. 选择 `GT3WCE_Project` 文件夹

### 2. 配置Python解释器

1. File → Settings (Ctrl+Alt+S)
2. Project → Python Interpreter
3. 点击齿轮图标 → Add
4. 选择 Conda Environment
5. Interpreter: 选择 `conda环境路径/envs/gt3wce/python`
6. Apply → OK

### 3. 运行配置

#### 运行main.py

1. 右键点击 `main.py`
2. Run 'main'

#### 或创建运行配置

1. Run → Edit Configurations
2. 点击 + → Python
3. 配置：
   - Name: `GT3WCE Main`
   - Script path: `路径/GT3WCE_Project/main.py`
   - Working directory: `路径/GT3WCE_Project`
4. Apply → OK

### 4. 调试模式

1. 在 `main.py` 中设置断点
2. 右键 → Debug 'main'
3. 可以单步执行，查看变量

## 🔍 常见问题解决

### 问题1：CuPy安装失败

**错误**：`Failed building wheel for cupy`

**解决**：
```bash
# 方法1：使用conda安装
conda install -c conda-forge cupy

# 方法2：使用预编译版本
pip install cupy-cuda11x --no-cache-dir

# 方法3：降级CUDA版本
# 检查兼容性：https://docs.cupy.dev/en/stable/install.html
```

### 问题2：GPU内存不足

**错误**：`OutOfMemoryError`

**解决**：
1. 编辑 `config.py`：
```python
MEMORY_CONFIG = {
    'memory_threshold_gb': 5.0,  # 降低阈值
}

GT3WCE_PARAMS = {
    'n_base_clusters': 20,  # 减少基聚类数
    'shapley_samples': 200,  # 减少采样
}
```

2. 关闭其他占用GPU的程序

### 问题3：数据集下载慢/失败

**解决**：
1. 程序会自动使用合成数据
2. 或手动下载：访问 [UCI ML Repository](https://archive.ics.uci.edu/ml/index.php)
3. 将数据放入 `data/cache/`

### 问题4：运行速度太慢

**优化**：
1. 确保GPU被正确使用：
```bash
nvidia-smi  # 查看GPU使用率
```

2. 减少实验参数：
```python
EXPERIMENT_CONFIG = {
    'n_runs': 5,  # 默认10次，减少到5次
}
```

3. 使用RAPIDS cuML（如果可能）

### 问题5：PyCharm找不到模块

**解决**：
1. 确保Working Directory正确
2. 右键项目根目录 → Mark Directory as → Sources Root
3. File → Invalidate Caches → Restart

## 📊 输出文件说明

运行完成后，`results/`目录结构：

```
results/
├── tables/
│   ├── results_20241209_143022.csv      # 完整结果
│   ├── results_20241209_143022.tex      # LaTeX表格
│   ├── nmi_table_20241209_143022.csv    # NMI汇总
│   └── ari_table_20241209_143022.csv    # ARI汇总
├── figures/                              # 图表（如果生成）
└── logs/
    └── experiment.log                    # 运行日志
```

## 🎓 填充论文结果

### 步骤1：找到最新结果

```bash
cd results/tables
ls -lt  # 按时间排序，最新的在最上面
```

### 步骤2：打开CSV文件

使用Excel或文本编辑器打开：
- `nmi_table_*.csv` - NMI结果
- `ari_table_*.csv` - ARI结果

### 步骤3：复制到论文

在LaTeX论文中找到实验结果表格，将数据填入：

**表\ref{tab:results_nmi}**和**表\ref{tab:results_ari}**

也可以直接使用生成的`.tex`文件。

## 💡 进阶使用

### 自定义数据集

```python
from data.loader import UCIDataLoader
from src.gt3wce import GT3WCE
import numpy as np

# 使用自己的数据
X = np.loadtxt('my_data.csv', delimiter=',')
y = np.loadtxt('my_labels.csv')

# 训练
model = GT3WCE(n_clusters=5)
model.fit(X)

# 获取结果
labels = model.labels_
three_way = model.get_three_way_labels()
```

### 修改算法参数

编辑 `config.py`，调整：
- Shapley值采样次数
- 三支决策阈值
- 稀疏化策略
- 基聚类生成策略

### 添加新的对比算法

在 `src/baselines.py` 中添加新类，然后在 `config.py` 中启用。

## 📞 获取帮助

如果遇到问题：

1. 查看 `results/logs/experiment.log`
2. 运行 `python quick_start.py` 诊断
3. 检查 GPU 状态：`nvidia-smi`
4. 查看完整错误堆栈

## ✅ 检查清单

安装完成后，确认：
- [ ] Python 3.10环境已创建
- [ ] 所有依赖已安装
- [ ] CuPy可以正常导入
- [ ] `python quick_start.py` 通过测试
- [ ] GPU在 `nvidia-smi` 中显示
- [ ] PyCharm项目配置正确

**准备好了吗？运行 `python main.py` 开始实验！** 🚀