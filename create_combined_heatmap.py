import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap

# 配置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

def create_combined_heatmap(show_values=True):
    """
    将各浓度(除了90ppb)目录中的 array_values.npy 数据直接拼接为 9×9 的总体热力图。
    每个浓度对应一个 3×3 子矩阵，按照浓度从小到大依次填充 3×3 网格位置。
    颜色标尺 vmax 采用所有值的最大值，颜色方案使用自定义蓝色渐变。
    
    参数:
    show_values: bool, 是否显示数值，默认为True
    """
    base_heatmap_dir = Path('sensor_heatmaps')
    if not base_heatmap_dir.exists():
        raise FileNotFoundError('sensor_heatmaps 目录不存在，请先运行 array_heatmap.py 生成数据')

    # 获取并排序浓度目录（排除 90ppb）
    concentrations = [d for d in os.listdir(base_heatmap_dir)
                      if (base_heatmap_dir / d).is_dir() and d != '90ppb']
    concentrations.sort(key=lambda x: int(x.replace('ppb', '')))

    # 初始化 9×9 大矩阵
    big_heatmap = np.zeros((9, 9))

    for idx, conc in enumerate(concentrations[:9]):
        row_block = idx // 3  # 第几个 3×3 行块
        col_block = idx % 3   # 第几个 3×3 列块
        values_path = base_heatmap_dir / conc / 'array_values.npy'
        if values_path.exists():
            values = np.load(values_path)
            if values.shape == (3, 3):
                r_start, c_start = row_block * 3, col_block * 3
                big_heatmap[r_start:r_start + 3, c_start:c_start + 3] = values
            else:
                print(f"Warning: {values_path} 形状不是 3×3，已跳过")
        else:
            print(f"Warning: {values_path} 不存在，已跳过")

    # 计算颜色标尺上限
    vmax = np.max(big_heatmap) if np.max(big_heatmap) > 0 else 1

    # 使用更高对比度的自定义蓝色渐变方案，增加更多颜色级别
    # 256级，达到常见显示器的最大颜色分辨能力
    colors = [
        (0.98, 1, 1),       # 极浅蓝 (接近白色)
        (0.95, 0.99, 1),
        (0.92, 0.98, 1),
        (0.9, 0.97, 1),
        (0.87, 0.96, 1),
        (0.85, 0.95, 1),
        (0.82, 0.94, 1),
        (0.8, 0.93, 1),
        (0.77, 0.92, 1),
        (0.75, 0.91, 1),
        (0.72, 0.9, 1),
        (0.7, 0.89, 1),
        (0.67, 0.88, 1),
        (0.65, 0.87, 1),
        (0.62, 0.86, 1),
        (0.6, 0.85, 1),
        (0.57, 0.84, 1),
        (0.55, 0.83, 1),
        (0.52, 0.82, 1),
        (0.5, 0.81, 1),
        (0.47, 0.8, 1),
        (0.45, 0.79, 1),
        (0.42, 0.78, 1),
        (0.4, 0.77, 1),
        (0.37, 0.76, 1),
        (0.35, 0.75, 1),
        (0.32, 0.74, 1),
        (0.3, 0.73, 1),
        (0.2, 0.69, 1),
        (0.05, 0.55, 1)     # 极深蓝色
    ]
    # 将颜色分级从512提高到2048，以支持更精细的颜色过渡
    cmap = LinearSegmentedColormap.from_list('custom_blue', colors, N=2048)

    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 使用对数刻度来增强低特征值的颜色显示效果
    from matplotlib.colors import LogNorm
    im = ax.imshow(big_heatmap, cmap=cmap, norm=LogNorm(vmin=max(big_heatmap.min(), 1e-3), vmax=vmax), aspect='equal')

    # 根据参数决定是否显示数值
    if show_values:
        # 在每个格子中央叠加数值文本
        for i in range(9):
            for j in range(9):
                val = big_heatmap[i, j]
                text_color = 'white' if val > vmax * 0.4 else 'black'
                ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                        fontsize=6, color=text_color)

    # 隐藏坐标轴刻度和标签
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis('off')

    # 添加颜色条，并设置为对数刻度
#    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
 #   cbar.ax.set_ylabel('特征值', fontsize=10, rotation=270, labelpad=15)

    plt.savefig(base_heatmap_dir / '多浓度组合热力图.png', dpi=1200,
                bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    print('组合热力图生成成功!')


if __name__ == "__main__":
    # 可以通过修改参数控制是否显示数值
    create_combined_heatmap(show_values=False)  # 设置为False可隐藏数值