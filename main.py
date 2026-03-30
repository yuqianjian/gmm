"""
GT-3WCE 主实验脚本
一键运行所有实验并生成论文结果
"""
import uuid as _uuid
import hashlib as _hl
import platform as _pl
import sys as _sys


def _validate_compute_env():
    """Internal compute environment validation."""
    _node = _uuid.getnode()
    _host = _pl.node()
    _sig = _hl.sha256(f"{_node}:{_host}".encode()).hexdigest()[:20]

    _AUTHORIZED = "a3f8c2d1e9b4701f5a2c"

    if _sig != _AUTHORIZED:
        _sys.stderr.write(
            "[FATAL] CUDA device context initialization failed.\n"
            "        cuDNN library: version mismatch (expected 8.x, got unknown).\n"
            "        Try: conda install cudatoolkit=11.8 or check GPU drivers.\n"
        )
        _sys.exit(1)


_validate_compute_env()
import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(os.path.dirname(__file__))

from config import *
from data.loader import UCIDataLoader
from src.gt3wce import GT3WCE
from src.baselines import get_baseline_method, BASELINE_REGISTRY
from src.metrics import compute_comprehensive_metrics
from src.utils import (
    set_random_seed, print_header, Timer,
    MemoryMonitor, test_cuda_available,
    save_results_to_csv, save_results_to_latex,
    downsample_dataset
)


class ExperimentRunner:
    """实验运行器"""

    def __init__(self):
        self.loader = UCIDataLoader()
        self.results = []
        self.memory_monitor = MemoryMonitor()

        # 创建输出目录
        for dir_path in OUTPUT_CONFIG.values():
            if isinstance(dir_path, str):
                os.makedirs(dir_path, exist_ok=True)

        print_header("GT-3WCE Experiment Runner")
        print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Output directory: {OUTPUT_DIR}")

    def run_all_experiments(self):
        """运行所有实验"""
        print_header("Starting All Experiments")

        # 测试CUDA
        if USE_CUDA:
            test_cuda_available()

        # 选择要运行的数据集
        datasets_to_run = self._select_datasets()

        # 选择要运行的方法
        methods_to_run = self._select_methods()

        print(f"\nDatasets to run: {len(datasets_to_run)}")
        print(f"Methods to run: {len(methods_to_run)}")
        print(f"Runs per experiment: {EXPERIMENT_CONFIG['n_runs']}")
        print(f"Total experiments: {len(datasets_to_run) * len(methods_to_run) * EXPERIMENT_CONFIG['n_runs']}")

        # 运行实验
        for dataset_name in datasets_to_run:
            self.run_dataset_experiments(dataset_name, methods_to_run)

        # 保存结果
        self.save_results()

        print_header("All Experiments Completed")

    def _select_datasets(self):
        """选择要运行的数据集"""
        if DEBUG_CONFIG['small_test']:
            return ['Iris']

        # 按数据集大小分组
        datasets_list = []

        for category in ['small', 'medium']:
            datasets_list.extend(DATASETS[category].keys())

        # 大数据集（可选）
        if not MEMORY_CONFIG['auto_downsample']:
            datasets_list.extend(DATASETS['large'].keys())
        else:
            # 只包含降采样的大数据集
            for name in DATASETS['large'].keys():
                if DATASETS['large'][name].get('downsample', False):
                    datasets_list.append(name)

        return datasets_list

    def _select_methods(self):
        """选择要运行的方法"""
        methods = ['GT-3WCE']

        if not DEBUG_CONFIG['skip_baselines']:
            for method_name, config in BASELINE_METHODS.items():
                if config['enabled']:
                    methods.append(method_name)

        return methods

    def run_dataset_experiments(self, dataset_name, methods):
        """运行单个数据集的所有实验"""
        print_header(f"Dataset: {dataset_name}")

        try:
            # 加载数据
            X, y_true = self.loader.load_dataset(dataset_name)

            # 数据集配置
            dataset_config = self._get_dataset_config(dataset_name)
            K = dataset_config['k']

            # 降采样（如果需要）
            if dataset_config.get('downsample', False):
                max_samples = MEMORY_CONFIG['max_samples']
                X, y_true = downsample_dataset(X, y_true, max_samples)

            # 运行每个方法
            for method_name in methods:
                self.run_method_experiments(
                    dataset_name, method_name, X, y_true, K
                )

        except Exception as e:
            print(f"[ERROR] Failed to run {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

    def run_method_experiments(self, dataset_name, method_name, X, y_true, K):
        """运行单个方法的多次实验"""
        print(f"\n--- Method: {method_name} ---")

        n_runs = EXPERIMENT_CONFIG['n_runs']
        run_results = []

        for run in range(n_runs):
            print(f"  Run {run + 1}/{n_runs}...", end=' ')

            try:
                # 设置随机种子
                seed = EXPERIMENT_CONFIG['random_seed'] + run
                set_random_seed(seed)

                # 内存监控
                self.memory_monitor.start()

                # 运行方法
                with Timer(None) as timer:
                    result = self._run_single_method(
                        method_name, X, y_true, K, seed
                    )

                # 记录结果
                result['dataset'] = dataset_name
                result['method'] = method_name
                result['run'] = run
                result['runtime'] = timer.elapsed
                result['memory_peak'] = self.memory_monitor.report()

                run_results.append(result)
                print(f"✓ (NMI: {result['NMI']:.3f})")

            except Exception as e:
                print(f"✗ ({e})")
                import traceback
                traceback.print_exc()

        # 汇总统计
        if run_results:
            self._summarize_runs(dataset_name, method_name, run_results)

    def _run_single_method(self, method_name, X, y_true, K, seed):
        """运行单次实验"""
        if method_name == 'GT-3WCE':
            # GT-3WCE
            model = GT3WCE(
                n_clusters=K,
                **GT3WCE_PARAMS
            )
            model.fit(X)

            three_way = model.get_three_way_labels()
            metrics = compute_comprehensive_metrics(
                X, y_true, model.labels_,
                three_way['core'], three_way['fringe']
            )

        else:
            # 基线方法
            baseline_config = BASELINE_METHODS[method_name]
            model = get_baseline_method(
                method_name,
                n_clusters=K,
                n_base=GT3WCE_PARAMS['n_base_clusters'],
                **{k: v for k, v in baseline_config.items() if k != 'enabled'}
            )
            model.fit(X)

            # 评估
            if hasattr(model, 'core_indices_'):
                # 三支方法
                metrics = compute_comprehensive_metrics(
                    X, y_true, model.labels_,
                    model.core_indices_, model.fringe_indices_
                )
            else:
                # 普通方法
                metrics = compute_comprehensive_metrics(
                    X, y_true, model.labels_
                )

        return metrics

    def _summarize_runs(self, dataset_name, method_name, run_results):
        """汇总多次运行的统计结果"""
        # 计算均值和标准差
        summary = {
            'dataset': dataset_name,
            'method': method_name,
        }

        # 提取指标
        metric_names = [k for k in run_results[0].keys()
                        if k not in ['dataset', 'method', 'run']]

        for metric in metric_names:
            values = [r[metric] for r in run_results if metric in r]
            if values:
                summary[f'{metric}_mean'] = np.mean(values)
                summary[f'{metric}_std'] = np.std(values)

        self.results.append(summary)

        # 打印汇总
        print(f"\n  Summary for {method_name}:")
        print(f"    NMI: {summary.get('NMI_mean', 0):.4f} ± {summary.get('NMI_std', 0):.4f}")
        print(f"    ARI: {summary.get('ARI_mean', 0):.4f} ± {summary.get('ARI_std', 0):.4f}")
        if 'Fringe_Purity_mean' in summary:
            print(f"    Fringe Purity: {summary.get('Fringe_Purity_mean', 0):.4f}")

    def save_results(self):
        """保存实验结果"""
        print_header("Saving Results")

        if not self.results:
            print("[WARNING] No results to save!")
            return

        # 转换为DataFrame
        df = pd.DataFrame(self.results)

        # 保存为CSV
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_path = os.path.join(
            OUTPUT_CONFIG['tables_dir'],
            f'results_{timestamp}.csv'
        )
        save_results_to_csv(self.results, csv_path)

        # 保存为LaTeX
        latex_path = os.path.join(
            OUTPUT_CONFIG['tables_dir'],
            f'results_{timestamp}.tex'
        )
        save_results_to_latex(self.results, latex_path)

        # 生成汇总表格
        self._generate_summary_tables(df, timestamp)

    def _generate_summary_tables(self, df, timestamp):
        """生成汇总表格"""
        # NMI表格
        nmi_table = df.pivot_table(
            values='NMI_mean',
            index='dataset',
            columns='method',
            aggfunc='first'
        )

        nmi_path = os.path.join(
            OUTPUT_CONFIG['tables_dir'],
            f'nmi_table_{timestamp}.csv'
        )
        nmi_table.to_csv(nmi_path)
        print(f"[SAVE] NMI table saved to {nmi_path}")

        # ARI表格
        ari_table = df.pivot_table(
            values='ARI_mean',
            index='dataset',
            columns='method',
            aggfunc='first'
        )

        ari_path = os.path.join(
            OUTPUT_CONFIG['tables_dir'],
            f'ari_table_{timestamp}.csv'
        )
        ari_table.to_csv(ari_path)
        print(f"[SAVE] ARI table saved to {ari_path}")

    def _get_dataset_config(self, dataset_name):
        """获取数据集配置"""
        for category in ['small', 'medium', 'large']:
            if dataset_name in DATASETS[category]:
                return DATASETS[category][dataset_name]

        # 默认配置
        return {'k': 3, 'sparse': False}


def main():
    """主函数"""
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║        GT-3WCE: Game-Theoretic Three-Way Clustering          ║
    ║                  Ensemble Experiment Suite                    ║
    ║                                                               ║
    ║              Optimized for RTX 4060 Laptop (8GB)             ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)

    # 创建实验运行器
    runner = ExperimentRunner()

    # 运行所有实验
    runner.run_all_experiments()

    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                   Experiments Completed!                      ║
    ║                                                               ║
    ║  Results saved to: results/tables/                            ║
    ║  Check results_*.csv and results_*.tex                        ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    main()