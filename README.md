# GT-3WCE 实验项目

基于博弈论的自适应阈值三支聚类集成方法（Game-Theoretic Three-Way Clustering Ensemble）

**针对 RTX 4060 Laptop (8GB 显存) 优化**

---

## 📋 项目结构

```
GT-3WCE-Project/
├── config.py              # 配置文件（所有参数在这里）
├── requirements.txt       # Python依赖
├── main.py               # 一键运行入口 ⭐
├── README.md             # 本文件
├── data/
│   └── loader.py         # UCI数据集加载器
├── src/
│   ├── __init__.py
│   ├── gt3wce.py        # GT-3WCE核心算法
│   ├── shapley.py       # Shapley值计算（CUDA优化）
│   ├── coassoc.py       # 共关联矩阵（稀疏+CUDA）
│   ├── baselines.py     # 对比算法
│   ├── metrics.py       # 评估指标
│   └── utils.py         # 工具函数
└── results/              # 实验结果输出目录
    ├── tables/           # CSV和LaTeX表格
    ├── figures/          # 图表
    └── logs/             # 日志文件
```

---

## 🚀 快速开始

### 1. 安装依赖

#### 选项A：基础安装（CPU版本）
```bash
pip install -r requirements.txt
```

#### 选项B：GPU加速（推荐）
```bash
# 安装CuPy（根据CUDA版本选择）
pip install cupy-cuda11x  # 如果是CUDA 11.x
# 或
pip install cupy-cuda12x  # 如果是CUDA 12.x

# 安装其他依赖
pip install -r requirements.txt
```

#### 选项C：RAPIDS cuML（最佳性能，可选）
```bash
conda create -n gt3wce python=3.10
conda activate gt3wce
conda install -c rapidsai -c conda-forge -c nvidia \
    cuml=23.10 python=3.10 cudatoolkit=11.8
pip install -r requirements.txt
```

### 2. 验证CUDA环境

```bash
python -c "import cupy as cp; print('CUDA available!'); print(cp.cuda.Device(0).name)"
```

### 3. 一键运行所有实验

```bash
python main.py
```

**就这么简单！** 程序会自动：
- 下载UCI数据集
- 运行GT-3WCE和所有基线算法
- 保存结果到`results/tables/`
- 生成LaTeX表格用于论文

---

## ⚙️ 配置选项

所有参数都在`config.py`中，关键配置：

### 数据集选择
```python
# 在config.py中修改
DATASETS = {
    'small': ['Iris', 'Wine', 'Glass', ...],  # 小数据集
    'medium': ['Vehicle', 'Segmentation', ...],  # 中等数据集
    'large': ['Pendigits', 'Letter', ...],  # 大数据集（需降采样）
}
```

### GPU内存管理
```python
GPU_MEMORY_GB = 8  # RTX 4060 Laptop显存
MEMORY_CONFIG = {
    'auto_sparse': True,  # 自动启用稀疏矩阵
    'memory_threshold_gb': 6.0,  # 安全阈值
}
```

### GT-3WCE参数
```python
GT3WCE_PARAMS = {
    'shapley_samples': 500,  # Shapley值采样次数
    'alpha_v': 0.6,  # 一致性-多样性权衡
    'gamma': 0.15,  # 三支决策阈值
    'n_base_clusters': 30,  # 基聚类数量
}
```

### 调试模式
```python
DEBUG_CONFIG = {
    'small_test': True,  # 仅运行Iris数据集（快速测试）
    'skip_baselines': False,  # 跳过基线算法
}
```

---

## 📊 实验结果

运行完成后，结果保存在：

### CSV格式
```
results/tables/results_YYYYMMDD_HHMMSS.csv
results/tables/nmi_table_YYYYMMDD_HHMMSS.csv
results/tables/ari_table_YYYYMMDD_HHMMSS.csv
```

### LaTeX格式（直接用于论文）
```
results/tables/results_YYYYMMDD_HHMMSS.tex
```

### 结果示例
| Dataset | GT-3WCE NMI | EAC NMI | TWC-EAC NMI |
|---------|-------------|---------|-------------|
| Iris    | 0.87±0.02   | 0.82±0.03| 0.84±0.02  |
| Wine    | 0.76±0.03   | 0.71±0.04| 0.73±0.03  |
| ...     | ...         | ...     | ...         |

---

## 🎯 使用场景

### 场景1：快速测试（5分钟）
```python
# 在config.py中设置
DEBUG_CONFIG = {
    'small_test': True,  # 只运行Iris
    'skip_baselines': True,  # 只测GT-3WCE
}
```

### 场景2：完整实验（2-3小时）
```python
# 使用默认配置
DEBUG_CONFIG = {
    'small_test': False,
    'skip_baselines': False,
}
```

### 场景3：自定义数据集
```python
from data.loader import UCIDataLoader
from src.gt3wce import GT3WCE

# 加载数据
loader = UCIDataLoader()
X, y = loader.load_dataset('Wine')

# 训练模型
model = GT3WCE(n_clusters=3, shapley_samples=500)
model.fit(X)

# 获取结果
three_way_labels = model.get_three_way_labels()
print(f"Core samples: {len(three_way_labels['core'])}")
print(f"Fringe samples: {len(three_way_labels['fringe'])}")
```

---

## 🔧 故障排查

### 问题1：CUDA内存不足
**症状**：`CuPy OutOfMemoryError`

**解决方案**：
1. 在`config.py`中降低内存阈值：
```python
MEMORY_CONFIG['memory_threshold_gb'] = 5.0
```

2. 启用更激进的稀疏化：
```python
GT3WCE_PARAMS['sparse_threshold'] = 0.1  # 增大阈值
```

3. 减少基聚类数量：
```python
GT3WCE_PARAMS['n_base_clusters'] = 20
```

### 问题2：CuPy未安装
**症状**：`ModuleNotFoundError: No module named 'cupy'`

**解决方案**：
```bash
# 检查CUDA版本
nvcc --version

# 安装对应版本的CuPy
pip install cupy-cuda11x  # 或 cupy-cuda12x
```

### 问题3：数据集下载失败
**症状**：`Failed to load dataset`

**解决方案**：
- 数据集会自动使用合成数据替代
- 或手动下载UCI数据集放到`data/cache/`

### 问题4：运行速度慢
**可能原因**：
1. 没有使用GPU加速
2. Shapley采样次数过多

**解决方案**：
```python
# 减少采样
GT3WCE_PARAMS['shapley_samples'] = 200

# 或使用快速近似模式（在gt3wce.py中）
calculator.compute_fast_approximation(ensemble)
```

---

## 📈 性能基准

在RTX 4060 Laptop上的预期性能：

| 数据集 | 样本数 | GT-3WCE时间 | 内存占用 |
|--------|--------|-------------|----------|
| Iris   | 150    | 8秒         | <100MB   |
| Wine   | 178    | 10秒        | <100MB   |
| Vehicle| 846    | 30秒        | 200MB    |
| Segmentation | 2310 | 2分钟  | 800MB    |
| Optdigits | 5620 | 5分钟      | 2GB      |

---

## 🏆 论文复现

### 填充实验结果到LaTeX论文

1. 运行实验：
```bash
python main.py
```

2. 找到生成的表格文件：
```
results/tables/nmi_table_YYYYMMDD_HHMMSS.csv
results/tables/ari_table_YYYYMMDD_HHMMSS.csv
```

3. 将结果复制到论文的表格中（替换`[实验结果待填入]`）

### 生成图表
```python
# TODO: 使用results/中的数据生成图表
# 参数敏感性、消融实验等
```

---

## 📝 引用

如果使用本代码，请引用：

```bibtex
@article{gt3wce2024,
  title={基于博弈论的自适应阈值三支聚类集成方法},
  author={作者姓名},
  journal={期刊名称},
  year={2024}
}
```

---

## 🤝 贡献

欢迎提issue和PR！

---

## 📜 许可证

MIT License

---

## 💡 技巧

### 加速实验
1. 使用SSD存储数据
2. 关闭其他GPU占用程序
3. 使用`DEBUG_CONFIG['small_test']=True`先测试
4. 批量运行时使用`nohup python main.py &`后台运行

### 节省显存
1. 启用混合精度（可选）：
```python
CUDA_CONFIG['use_mixed_precision'] = True
```

2. 减小批处理大小：
```python
GT3WCE_PARAMS['shapley_batch_size'] = 25
```

---

## 📞 联系方式

有问题？联系：
- Email: your.email@university.edu
- GitHub: [项目地址]

---

**祝实验顺利！🎉**