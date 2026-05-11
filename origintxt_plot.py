import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import os

def butter_bandpass_filter(data, lowcut, highcut, fs, order=2):
    """
    经典巴特沃斯带通滤波器
    :param order: 针对极低频率（如0.01Hz），建议阶数不要太高（2-4阶），以增加数值稳定性
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    # 检查频率是否越界
    if low <= 0 or high >= 1:
        raise ValueError("滤波频率必须在 0 和采样频率的一半之间")
        
    b, a = butter(order, [low, high], btype='band')
    
    # 【核心修复】确保数据中没有 NaN 或 Inf，否则输出将全为 NaN
    # 使用 0 填充缺失值，或者使用线性插值
    clean_data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    y = filtfilt(b, a, clean_data)
    return y

def process_and_plot(file_path, fs=100, band_fn=[0.01, 5]):
    print(f"正在读取: {file_path}")
    
    # 1. 读取数据
    try:
        # 使用 pandas 读取，强制将 value 转为数值，无法转换的变为 NaN
        df = pd.read_table(file_path, header=None, names=['time', 'value'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
    except Exception as e:
        print(f"读取失败: {e}")
        return

    # 2. 检查并报告数据质量
    nan_count = df['value'].isna().sum()
    if nan_count > 0:
        print(f"警告：检测到 {nan_count} 个缺失值 (NaN)，已自动填充为 0。")

    # 3. 滤波
    raw_signal = df['value'].values
    try:
        filtered_signal = butter_bandpass_filter(raw_signal, band_fn[0], band_fn[1], fs)
    except Exception as e:
        print(f"滤波失败: {e}")
        return

    # 4. 绘图
    n_plot = 10 * 60 * fs
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    
    # 原始信号 (由于数据量大，使用降采样绘图可以显著提高速度)
    ax1.plot(raw_signal[:n_plot], color='gray', linewidth=0.5, label='Raw Data')
    ax1.set_title("Original Signal")
    ax1.legend()
    ax1.grid(True)

    # 滤波信号
    ax2.plot(filtered_signal[:n_plot], color='red', linewidth=0.8, label='Filtered (Butterworth)')
    ax2.set_title(f"Bandpass Filtered: {band_fn[0]} - {band_fn[1]} Hz")
    ax2.set_xlabel("Samples")
    ax2.legend()
    ax2.grid(True)

    # 检查结果是否全为0或NaN (调试输出)
    print(f"滤波后信号最大值: {np.max(np.abs(filtered_signal)):.6f}")

    plt.tight_layout()
    plt.show()

# --- 配置 ---
file_path = r"D:\Data\2019-10-01-ZD-100-01.txt"
if os.path.exists(file_path):
    process_and_plot(file_path, fs=100, band_fn=[0.01, 5])
else:
    print("文件路径错误")