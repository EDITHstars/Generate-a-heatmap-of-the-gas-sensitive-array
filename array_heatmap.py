import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, PowerNorm
from scipy.signal import find_peaks, savgol_filter
from pathlib import Path

# 配置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

def process_sensor_data(df, sensor_id):
    """
    处理传感器数据，提取所有浓度的气敏峰数据
    """
    processed_data_by_concentration = {}
    
    concentration_col = 'Concentration'
    time_col = 'TIME'
    ai_col = 'AI'
    
    baseline_ai_values = []
    start_collecting = False
    
    for idx, row in df.iterrows():
        concentration = str(row[concentration_col])
        if concentration.lower() == 'nan':
            continue
            
        time = row[time_col]
        ai = float(row[ai_col]) * 1e11
        
        if not start_collecting:
            if pd.notna(ai):
                baseline_ai_values.append(ai)
            if concentration == "10ppb" and len(baseline_ai_values) > 0:
                start_collecting = True
        
        if pd.notna(time) and pd.notna(ai) and concentration != 'nan':
            if concentration not in processed_data_by_concentration:
                processed_data_by_concentration[concentration] = []
            
            processed_data_by_concentration[concentration].append((float(time), ai))
    
    if baseline_ai_values:
        baseline = min(baseline_ai_values)
    else:
        baseline = min([float(row[ai_col]) * 1e11 for _, row in df.iterrows() if pd.notna(row[ai_col])])
    
    # 确保基线值是普通浮点数
    baseline = float(baseline)
    
    # 找到10ppb浓度下的数据
    ten_ppb_data = []
    for time, ai in processed_data_by_concentration.get('10ppb', []):
        ten_ppb_data.append(ai)
    
    return [{'concentration': conc, 'data': data, 'baseline': baseline} for conc, data in processed_data_by_concentration.items()]

def extract_features(processed_data, sensor_id):
    """
    从处理后的数据中提取特征，使用各自器件的基线值
    """
    if not processed_data:
        return None
    
    data = processed_data[0]
    # 使用data['data']来获取AI值
    ai_values = [item[1] for item in data['data']]
    time_values = [item[0] for item in data['data']]
    
    # 确保基线值是普通浮点数
    baseline = float(data['baseline'])
    
    # 使用基线值进行计算
    max_response = np.max(ai_values)
    # 新的峰高计算方式：浓度标签内最高的电流值除以基线值
    peak_height = float(max_response / baseline)
    peak_area = float(np.sum(np.abs(ai_values))) / 100
    peak_width = float(np.max(time_values) - np.min(time_values)) / 10
    response_time = float(np.min(time_values)) 
    
    max_idx = np.argmax(ai_values)
    fall_slope = abs(float(np.mean(np.diff(ai_values[max_idx:])))) * 10 if max_idx < len(ai_values) - 1 else 0.0
    fall_time = float(time_values[-1] - time_values[max_idx]) if max_idx < len(ai_values) - 1 else 0.0
    
    features = {
        'peak_height': peak_height,
        'peak_width': peak_width,
        'response_time': response_time,
        'peak_area': peak_area,
        'fall_slope': fall_slope,
        'fall_time': fall_time
    }

    

    return features

def combine_features(features, weights=None):
    """
    组合多个特征，使用指定权重计算加权平均值
    """
    if not features:
        return 0
    
    # ------------------ 特征值异常压缩 ------------------
    # 若 response_time 或 peak_area >= 150，则将其缩小 10 倍，避免对加权结果造成过大影响
    for k in ('response_time', 'peak_area'):
        if k in features and features[k] >= 150:
            features[k] = features[k] / 10
    # ---------------------------------------------------

    if weights is None:
        weights = {
            'response_time': 0.01,       # 响应开始时间权重
            'peak_width': 0.1,      # 响应时间宽度权重
            'fall_time': 0.1,       # 下降时间权重
            'peak_height': 0.6,      # 峰高权重
            'peak_area': 0.1,        # 峰面积权重
            'fall_slope': 0.3       # 下降斜率权重
        }
    
    # 直接加权求和得到绝对特征值，不再做本器件内部归一化
    combined_value = sum(features.get(k, 0) * weights[k] for k in weights)
    return combined_value

def generate_sensor_heatmap(features, sensor_id):
    """
    生成单个器件的热力图，显示6个固定特征
    """
    if not features:
        print(f"Warning: No features for sensor {sensor_id}")
        return None
    
    fig = plt.figure(figsize=(16, 4))
    gs = fig.add_gridspec(1, 7, width_ratios=[1,1,1,1,1,1,0.2])
    
    feature_desc = {
        #'response_time': '响应开始时间',
        #'peak_width': '响应时间宽度',
        #'fall_time': '下降时间',
        #'peak_height': '峰高',
        #'peak_area': '峰面积',
        #'fall_slope': '下降斜率'

        'response_time': '峰态系数',
        'peak_width': '响应时间宽度',
        'fall_time': '上升/下降时间比',
        'peak_height': '归一化峰高',
        'peak_area': '峰面积占比',
        'fall_slope': '下降斜率'
    }
    
    feature_values = list(features.values())
    normalized_values = []
    max_feature_value = max(feature_values)
    
    # 统一的归一化处理
    for value in feature_values:
        if value > 0:
            normalized_values.append(value / max_feature_value)
        else:
            normalized_values.append(0.1)  # 避免零值导致色块显示异常
    
    combined_value = combine_features(features)
    
    for i, (feature, value) in enumerate(features.items()):
        ax = fig.add_subplot(gs[0, i])
        
        # 使用原始特征值创建矩阵
        feature_matrix = np.array([[value] * 10] * 10)
        
        # 使用分段蓝色渐变：0-600 每 50 为一段（共 13 级）
        base_cmap = plt.get_cmap('Blues')
        segment_vals = np.linspace(0, 1, 13)  # 0–600 每 50 -> 13 段
        discrete_colors = [base_cmap(v) for v in segment_vals]
        cmap = LinearSegmentedColormap.from_list('Blues_50', discrete_colors, N=256)
        im = ax.imshow(feature_matrix, cmap=cmap, vmin=0, vmax=600)
        ax.axis('off')
        
        # 显示特征名称和值
        ax.text(0.5, 1.3, feature_desc.get(feature, feature),
                transform=ax.transAxes, ha='center', va='center',
                fontsize=10, weight='bold')
        ax.text(0.5, 0.5, f'{value:.2f}',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=10, color='white' if normalized_values[i] > 0.5 else 'black')
    
    ax_combined = fig.add_subplot(gs[0, 6])
    combined_matrix = np.array([[combined_value] * 10] * 10)
    im = ax_combined.imshow(combined_matrix, cmap='Blues', vmin=0, vmax=max_feature_value)
    ax_combined.axis('off')
    
    ax_combined.text(0.5, 0.5, f'{combined_value:.2f}',
                    transform=ax_combined.transAxes, ha='center', va='center',
                    fontsize=10, color='white' if combined_value > 0.5 else 'black')
    
    cbar_ax = fig.add_subplot(gs[0, 6])
    cbar = fig.colorbar(im, cax=cbar_ax, extend='max')
    cbar.ax.set_ylabel('特征值', fontsize=10, rotation=270, labelpad=15)
    cbar.ax.tick_params(labelsize=8)
    
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.3, hspace=0.1)
    
    return fig

def generate_array_heatmap(sensor_features, sensor_ids):
    """
    生成3x3像素格的紧凑热力图，使用传感器的特征值
    """
    heatmap = np.zeros((3, 3))
    
    fig, ax = plt.subplots(figsize=(6, 6))
    
    for i, sensor_id in enumerate(sensor_ids):
        row = i // 3
        col = i % 3
        
        features = sensor_features.get(sensor_id)
        if features:
            combined_value = combine_features(features)
            heatmap[row, col] = combined_value
        else:
            heatmap[row, col] = 0.1
    
    # 颜色渐变：以 0-1 范围内每 0.05 为一段，共 21 级颜色
    base_cmap = plt.get_cmap('Blues')
    # 使用 np.arange 生成 0 到 1（包含 1）的序列，步长为 0.05
    segment_values = np.arange(0, 1.0001, 0.05)
    colors = [base_cmap(v) for v in segment_values]
    cmap = LinearSegmentedColormap.from_list('custom_blue_0_05', colors, N=256)
    
    # 设置颜色标尺范围动态调整，vmax 取 heatmap 的最大值，防止所有值被压缩到同一颜色
    # 采用对数归一化增强高值差异，可更好区分高浓度
    norm = LogNorm(vmin=0.5, vmax=600)
    im = ax.imshow(heatmap, cmap=cmap, norm=norm, aspect='equal')
    
   
    
    ax.axis('off')
    
    # 修改: 添加pad_inches=0减少空白边距
    plt.savefig('array_heatmap.png', dpi=600, bbox_inches='tight', pad_inches=0)
    # 保存热力图数值矩阵，供组合热力图显示数值
    np.save('array_values.npy', heatmap)

def generate_fused_heatmap(sensor_features_by_concentration, sensor_ids):
    """
    生成融合所有浓度的热力图，并显示颜色标尺
    """
    fused_heatmap = np.zeros((3, 3))
    
    for i, sensor_id in enumerate(sensor_ids):
        row = i // 3
        col = i % 3
        
        all_concentration_features = []
        for conc, features_dict in sensor_features_by_concentration.items():
            if sensor_id in features_dict:
                all_concentration_features.append(
                    combine_features(features_dict[sensor_id])
                )
        
        # 使用最大值而非平均值来代表该器件的综合表现
        if all_concentration_features:
            fused_heatmap[row, col] = np.mean(all_concentration_features)
        else:
            fused_heatmap[row, col] = 0.1
    
    # 修改: 创建一个带有颜色标尺的布局，调整颜色标尺位置
    fig, axs = plt.subplots(1, 2, figsize=(8, 4), gridspec_kw={'width_ratios': [1, 0.05], 'wspace': 0.3})
    
    # 使用相同的4级蓝色渐变方案
    colors = [
        (0.85, 0.95, 1),    # 浅蓝色 (0.0-0.25)
        (0.5, 0.75, 1),     # 中蓝色 (0.25-0.35)
        (0.3, 0.65, 1),     # 深蓝色 (0.35-0.45)
        (0.1, 0.55, 1)      # 最深蓝色 (0.45-0.5)
    ]
    cmap = LinearSegmentedColormap.from_list('custom_blue', colors, N=256)
    
    # 设置颜色标尺范围为0-0.5
    # 根据新的绝对特征值范围（0~600）调整颜色标尺
    norm = PowerNorm(gamma=0.4, vmin=0, vmax=600)
    im = axs[0].imshow(fused_heatmap, cmap=cmap, norm=norm, aspect='equal')
    
    # 添加横纵坐标
    axs[0].set_xticks([0, 1, 2])
    axs[0].set_yticks([0, 1, 2])
    axs[0].set_xticklabels(['Sensor 1', 'Sensor 2', 'Sensor 3'])
    axs[0].set_yticklabels(['Sensor 4', 'Sensor 5', 'Sensor 6'])
    
    for i in range(3):
        for j in range(3):
            # 调整文本颜色判断阈值
            text_color = 'white' if fused_heatmap[i,j] > 0.25 else 'black'
            axs[0].text(j, i, f'{fused_heatmap[i,j]:.2f}',
                    ha='center', va='center', color=text_color,
                    fontsize=8)
    
    # 添加颜色标尺
    cbar = plt.colorbar(im, cax=axs[1])
    cbar.ax.set_ylabel('特征值', fontsize=10, rotation=270, labelpad=15)
    cbar.ax.tick_params(labelsize=8)
    
    plt.savefig('fused_concentration_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("融合浓度热力图生成成功!")

def main():
    # 丙酮器件阵列文件夹路径
    array_dir = Path(os.path.dirname(__file__)) / '湿度数据/甲醇-40%'
    
    # 创建热力图保存目录
    base_heatmap_dir = Path('sensor_heatmaps')
    base_heatmap_dir.mkdir(exist_ok=True)
    
    # 存储特征值字典（按浓度分类）
    sensor_features_by_concentration = {}
    sensor_ids = []

    # 遍历阵列文件夹中的器件数据
    for i in range(1, 10):  # 9个器件
        sensor_id = f"s{i}"
        data_file = array_dir / f"{sensor_id}.csv"
        print(f"\n处理传感器 {sensor_id} 数据...")
        print(f"数据文件路径: {data_file}")
        
        if data_file.exists():
            try:
                print("读取CSV文件...")
                data = pd.read_csv(data_file, skiprows=1, names=['Concentration', 'TIME', 'AI'])
                print(f"原始数据行数: {len(data)}")
                
                data['TIME'] = pd.to_numeric(data['TIME'], errors='coerce')
                data['AI'] = pd.to_numeric(data['AI'], errors='coerce')
                data = data.dropna(subset=['TIME', 'AI'])
                print(f"处理后数据行数: {len(data)}")
                
                processed_data_list = process_sensor_data(data, sensor_id)
                print(f"处理后数据块数量: {len(processed_data_list)}")
                
                if processed_data_list:
                    for data_block in processed_data_list:
                        concentration = data_block['concentration']
                        print(f"处理浓度: {concentration}")
                        
                        if concentration not in sensor_features_by_concentration:
                            sensor_features_by_concentration[concentration] = {}
                        
                        features = extract_features([data_block], sensor_id)
                        if features:
                            print(f"提取到特征: {features}")
                            conc_dir = base_heatmap_dir / concentration
                            conc_dir.mkdir(exist_ok=True)
                            
                            fig = generate_sensor_heatmap(features, sensor_id)
                            plt.savefig(conc_dir / f"sensor_{sensor_id}_heatmap.png")
                            plt.close(fig)
                            
                            sensor_features_by_concentration[concentration][sensor_id] = features
                            
                            if sensor_id not in sensor_ids:
                                sensor_ids.append(sensor_id)
            except Exception as e:
                print(f"处理传感器 {sensor_id} 时出错: {str(e)}")
        else:
            print(f"警告: 传感器 {sensor_id} 的数据文件不存在")


    # 为每个浓度生成阵列热力图
    for concentration, features_dict in sensor_features_by_concentration.items():
        if concentration.lower() == 'nan':
            print(f"跳过浓度 {concentration}（nan标签）")
            continue
            
        if features_dict:
            conc_dir = base_heatmap_dir / concentration
            conc_dir.mkdir(exist_ok=True)
            
            print(f"\n生成浓度 {concentration} 的阵列热力图...")
            generate_array_heatmap(features_dict, sensor_ids)
            
            if Path('array_heatmap.png').exists():
                target_path = conc_dir / 'array_heatmap.png'
                if target_path.exists():
                    target_path.unlink()
                os.rename('array_heatmap.png', target_path)
                # 同步移动数值矩阵文件
                npy_src = Path('array_values.npy')
                if npy_src.exists():
                    npy_target = conc_dir / 'array_values.npy'
                    if npy_target.exists():
                        npy_target.unlink()
                    os.rename(npy_src, npy_target)

    # 生成融合所有浓度的热力图
    if sensor_features_by_concentration:
        print("\n生成融合所有浓度的热力图...")
        generate_fused_heatmap(sensor_features_by_concentration, sensor_ids)
    else:
        print("No valid data found for any sensor!")

if __name__ == "__main__":
    main()