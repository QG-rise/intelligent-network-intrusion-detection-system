#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CICIDS2017数据集一站式预处理脚本
功能：合并原始分文件 → 清洗数据 → 特征标准化 → 拆分X/y → 保存结果
单独运行即可完成所有预处理工作，无需其他脚本
"""

import os
import re
import unicodedata
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple

# ===================== 可自定义配置项 =====================
RAW_DATA_DIR = "datasets/CSVs/MachineLearningCSV/"          # 原始CICIDS2017分文件存放目录
OUTPUT_DIR = "datasets/"            # 预处理后数据输出目录
MERGED_FILE_NAME = "cicids2017.csv" # 合并后的完整数据集文件名
X_FILE_NAME = "X.csv"                 # 特征集（仅数值型，可直接喂模型）
Y_FILE_NAME = "y.csv"                 # 标签集（0=BENIGN，1=ATTACK）
ENCODING = "ISO-8859-1"               # 数据集编码（适配CICIDS2017）
LABEL_MAP = {                         # 标签映射（可扩展其他攻击类型）
    "BENIGN": 0,
    "ATTACK": 1,
    "DDoS": 1,
    "PortScan": 1,
    "FTP-Patator": 1,
    "SSH-Patator": 1
}
# ==========================================================

def clean_invisible_chars(feat_name: str) -> str:
    """核心：清理特征名中的隐形字符（全角空格/控制字符/编码差异）"""
    if pd.isna(feat_name):
        return "unknown"
    # 1. 标准化Unicode（消除全角/半角、不同编码空格）
    feat_name = unicodedata.normalize('NFKC', feat_name)
    # 2. 替换所有空白字符为普通空格（编码32）
    feat_name = re.sub(r'\s+', ' ', feat_name)
    # 3. 去除不可见控制字符（\t/\n等）
    feat_name = re.sub(r'[\x00-\x1f\x7f]', '', feat_name)
    # 4. 去首尾空格，保证格式统一
    return feat_name.strip()

def merge_raw_files() -> pd.DataFrame:
    """步骤1：合并raw_data目录下所有原始CSV文件"""
    print("="*60)
    print("🚀 步骤1/3：合并原始数据集")
    print("="*60)
    
    # 检查原始目录
    if not os.path.exists(RAW_DATA_DIR):
        raise FileNotFoundError(f"❌ 原始数据目录不存在：{RAW_DATA_DIR}\n请将CICIDS2017原始CSV文件放入该目录！")
    
    # 筛选CSV文件
    csv_files = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith(".csv")]
    if not csv_files:
        raise ValueError(f"❌ {RAW_DATA_DIR}目录下无CSV文件！请放入CICIDS2017原始分文件（如Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv）")
    
    print(f"📌 找到 {len(csv_files)} 个原始文件：{csv_files}")
    
    # 合并文件
    merged_dfs = []
    for file in csv_files:
        file_path = os.path.join(RAW_DATA_DIR, file)
        try:
            df = pd.read_csv(
                file_path,
                encoding=ENCODING,
                sep=None,
                engine="python",
                on_bad_lines="skip"  # 跳过错误行
            )
            # 提前清理列名（解决特征名隐形差异）
            df.columns = [clean_invisible_chars(col) for col in df.columns]
            merged_dfs.append(df)
            print(f"✅ 加载成功：{file}（行数：{df.shape[0]}）")
        except Exception as e:
            print(f"❌ 加载失败：{file} → {str(e)[:50]}...")
            continue
    
    # 合并并重置索引
    merged_df = pd.concat(merged_dfs, ignore_index=True)
    print(f"\n📊 合并完成 → 总行数：{merged_df.shape[0]}, 总列数：{merged_df.shape[1]}")
    return merged_df

def clean_and_standardize(merged_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """步骤2/3：清洗数据+标准化（处理异常值/过滤非数值特征/标签编码）"""
    print("\n" + "="*60)
    print("🚀 步骤2/3：清洗并标准化数据集")
    print("="*60)
    
    # 检查Label列
    if "Label" not in merged_df.columns:
        raise ValueError("❌ 数据集缺失Label列！请确认原始文件格式正确")
    
    # 1. 处理异常值（inf/nan替换为0）
    merged_df = merged_df.replace([np.inf, -np.inf], np.nan)
    merged_df = merged_df.fillna(0)
    print("✅ 异常值处理完成（inf/nan→0）")
    
    # 2. 拆分特征和标签
    X = merged_df.drop(columns=["Label"])
    y = merged_df["Label"]
    
    # 3. 过滤非数值特征（仅保留int/float，模型只认数值）
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X = X[numeric_cols]
    print(f"✅ 过滤非数值特征 → 保留 {len(numeric_cols)} 个数值特征")
    print(f"📌 前5个特征名：{numeric_cols[:5]}")
    
    # 4. 标签编码（统一转为0/1）
    y = y.apply(
        lambda x: LABEL_MAP.get(x.strip().upper(), 1) if isinstance(x, str) else 1
    )
    print(f"✅ 标签编码完成 → 分布：{y.value_counts().to_dict()}（0=BENIGN，1=ATTACK）")
    
    # 最终清理（确保无空值）
    X = X.fillna(0)
    y = y.fillna(1)
    print(f"\n📊 清洗完成 → X.shape：{X.shape}, y.shape：{y.shape}")
    return X, y

def save_results(merged_df: pd.DataFrame, X: pd.DataFrame, y: pd.Series):
    """步骤3/3：保存预处理结果到datasets目录"""
    print("\n" + "="*60)
    print("🚀 步骤3/3：保存预处理结果")
    print("="*60)
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 保存合并后的完整数据集（含所有列，方便后续检查）
    merged_path = os.path.join(OUTPUT_DIR, MERGED_FILE_NAME)
    merged_df.to_csv(merged_path, index=False, encoding=ENCODING)
    print(f"✅ 保存合并数据集：{merged_path}")
    
    # 2. 保存特征集X（可直接喂模型，无字符串/多余列）
    x_path = os.path.join(OUTPUT_DIR, X_FILE_NAME)
    X.to_csv(x_path, index=False, encoding=ENCODING)
    print(f"✅ 保存特征集X：{x_path}")
    
    # 3. 保存标签集y（编码为0/1）
    y_path = os.path.join(OUTPUT_DIR, Y_FILE_NAME)
    y.to_csv(y_path, index=False, encoding=ENCODING, header=["Label"])
    print(f"✅ 保存标签集y：{y_path}")
    
    print(f"\n🎉 所有预处理完成！结果已保存到：{OUTPUT_DIR}")
    print(f"📌 关键说明：")
    print(f"   - {X_FILE_NAME}：仅数值特征，特征名无隐形差异，可直接用于模型训练/预测")
    print(f"   - {Y_FILE_NAME}：标签已编码为0（正常）/1（攻击）")

def main():
    """一站式运行：合并→清洗→保存"""
    try:
        # 步骤1：合并原始文件
        merged_df = merge_raw_files()
        
        # 步骤2：清洗+标准化
        X, y = clean_and_standardize(merged_df)
        
        # 步骤3：保存结果
        save_results(merged_df, X, y)
        
        print("\n" + "="*60)
        print("🏁 数据集预处理全流程完成！")
        print("="*60)
    except Exception as e:
        print(f"\n❌ 预处理失败：{e}")
        exit(1)

if __name__ == "__main__":
    main()