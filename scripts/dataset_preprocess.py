#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CICIDS2017数据集一站式预处理脚本（极致内存优化版）
核心改进：逐步骤落地文件+分块回写，全程不缓存完整数据在内存
"""

import os
import re
import unicodedata
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple

# ===================== 可自定义配置项 =====================
RAW_DATA_DIR = "datasets/CSVs/MachineLearningCSV/"  # 原始数据目录
OUTPUT_DIR = "datasets/"                            # 最终输出目录
TEMP_DIR = "datasets/temp"                          # 临时文件目录（每步处理结果落地）
MERGED_FILE_NAME = "cicids2017.csv"                 # 最终合并文件名
X_FILE_NAME = "X.csv"                               # 最终特征集文件名
Y_FILE_NAME = "y.csv"                               # 最终标签集文件名
ENCODING = "ISO-8859-1"                             # 数据集编码
CHUNK_SIZE = 10000                                  # 分块大小（可根据内存调整）
MAX_TOTAL_ROWS = None                               # 可选：限制总行数（None=全部）
LABEL_MAP = {                                       # 标签映射
    "BENIGN": 0,
    "ATTACK": 1,
    "DDoS": 1,
    "PortScan": 1,
    "FTP-Patator": 1,
    "SSH-Patator": 1
}
# ==========================================================

def clean_invisible_chars(feat_name: str) -> str:
    """清理特征名中的隐形字符"""
    if pd.isna(feat_name):
        return "unknown"
    feat_name = unicodedata.normalize('NFKC', feat_name)
    feat_name = re.sub(r'\s+', ' ', feat_name)
    feat_name = re.sub(r'[\x00-\x1f\x7f]', '', feat_name)
    return feat_name.strip()

def init_directories():
    """初始化目录（创建输出/临时目录）"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)
    print(f"✅ 初始化目录完成：输出目录={OUTPUT_DIR} | 临时目录={TEMP_DIR}")

def merge_raw_files_to_disk() -> str:
    """
    步骤1：分块合并原始文件并直接落地到临时文件（不缓存完整数据）
    返回：合并后的临时文件路径
    """
    print("="*60)
    print("🚀 步骤1/3：分块合并原始文件（落地到磁盘）")
    print("="*60)
    
    # 检查原始目录
    if not os.path.exists(RAW_DATA_DIR):
        raise FileNotFoundError(f"❌ 原始数据目录不存在：{RAW_DATA_DIR}")
    
    # 筛选CSV文件
    csv_files = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith(".csv")]
    if not csv_files:
        raise ValueError(f"❌ {RAW_DATA_DIR}下无CSV文件！")
    
    print(f"📌 找到 {len(csv_files)} 个原始文件：{csv_files}")
    print(f"📌 分块配置：每块{CHUNK_SIZE}行 | 总行数限制：{MAX_TOTAL_ROWS if MAX_TOTAL_ROWS else '无'}")
    
    # 合并结果临时文件路径
    merged_temp_path = os.path.join(TEMP_DIR, "merged_raw_temp.csv")
    # 先清空已有文件
    if os.path.exists(merged_temp_path):
        os.remove(merged_temp_path)
    
    total_loaded_rows = 0
    file_count = 0
    
    for file in csv_files:
        file_count += 1
        file_path = os.path.join(RAW_DATA_DIR, file)
        print(f"\n📄 处理文件 {file_count}/{len(csv_files)}：{file}")
        
        try:
            # 分块读取单个文件
            chunk_iter = pd.read_csv(
                file_path,
                encoding=ENCODING,
                sep=None,
                engine="python",
                on_bad_lines="skip",
                chunksize=CHUNK_SIZE
            )
            
            chunk_num = 0
            for chunk in chunk_iter:
                chunk_num += 1
                # 清理列名
                chunk.columns = [clean_invisible_chars(col) for col in chunk.columns]
                
                # 行数限制切片
                if MAX_TOTAL_ROWS is not None:
                    remaining_rows = MAX_TOTAL_ROWS - total_loaded_rows
                    if remaining_rows <= 0:
                        break
                    chunk = chunk.iloc[:remaining_rows]
                
                # 直接追加写入临时文件（核心：不缓存，直接落地）
                header = (not os.path.exists(merged_temp_path)) and (chunk_num == 1) and (file_count == 1)
                chunk.to_csv(
                    merged_temp_path,
                    mode='a',          # 追加模式
                    header=header,     # 仅第一块写表头
                    index=False,
                    encoding=ENCODING
                )
                
                # 更新计数
                loaded_rows = chunk.shape[0]
                total_loaded_rows += loaded_rows
                print(f"   ✅ 块{chunk_num}：加载{loaded_rows}行 | 累计{total_loaded_rows}行 → 已写入临时文件")
                
                # 达到行数限制终止
                if MAX_TOTAL_ROWS is not None and total_loaded_rows >= MAX_TOTAL_ROWS:
                    print(f"📌 已达总行数限制{MAX_TOTAL_ROWS}，停止加载")
                    break
            
            if MAX_TOTAL_ROWS is not None and total_loaded_rows >= MAX_TOTAL_ROWS:
                break
            
        except Exception as e:
            print(f"❌ 加载失败：{file} → {str(e)[:50]}...")
            continue
    
    print(f"\n📊 合并完成 → 总行数：{total_loaded_rows} | 临时文件：{merged_temp_path}")
    print(f"✅ 步骤1完成：合并结果已落地到临时文件，内存已释放")
    return merged_temp_path

def clean_data_from_disk(merged_temp_path: str) -> Tuple[str, str]:
    """
    步骤2：从临时文件分块读取，清洗后分别落地特征和标签文件（不缓存完整数据）
    返回：(清洗后的特征临时文件路径, 标签临时文件路径)
    """
    print("\n" + "="*60)
    print("🚀 步骤2/3：分块清洗数据（从磁盘读取，落地到磁盘）")
    print("="*60)
    
    # 清洗后的临时文件路径
    X_temp_path = os.path.join(TEMP_DIR, "cleaned_X_temp.csv")
    y_temp_path = os.path.join(TEMP_DIR, "cleaned_y_temp.csv")
    # 清空已有文件
    for path in [X_temp_path, y_temp_path]:
        if os.path.exists(path):
            os.remove(path)
    
    # 分块读取合并后的临时文件
    chunk_iter = pd.read_csv(
        merged_temp_path,
        encoding=ENCODING,
        chunksize=CHUNK_SIZE
    )
    
    chunk_num = 0
    total_cleaned_rows = 0
    
    for chunk in chunk_iter:
        chunk_num += 1
        print(f"🔧 处理清洗块{chunk_num}...")
        
        # 1. 检查Label列
        if "Label" not in chunk.columns:
            raise ValueError("❌ 数据集缺失Label列！")
        
        # 2. 处理异常值
        chunk = chunk.replace([np.inf, -np.inf], np.nan)
        chunk = chunk.fillna(0)
        
        # 3. 拆分特征和标签
        X_chunk = chunk.drop(columns=["Label"])
        y_chunk = chunk["Label"]
        
        # 4. 过滤非数值特征
        numeric_cols = X_chunk.select_dtypes(include=[np.number]).columns.tolist()
        X_chunk = X_chunk[numeric_cols]
        
        # 5. 标签编码
        y_chunk = y_chunk.apply(
            lambda x: LABEL_MAP.get(x.strip().upper(), 1) if isinstance(x, str) else 1
        )
        
        # 6. 追加写入临时文件（核心：不缓存，直接落地）
        header = (chunk_num == 1)
        # 写入特征
        X_chunk.to_csv(
            X_temp_path,
            mode='a',
            header=header,
            index=False,
            encoding=ENCODING
        )
        # 写入标签
        y_chunk.to_frame(name="Label").to_csv(
            y_temp_path,
            mode='a',
            header=header,
            index=False,
            encoding=ENCODING
        )
        
        total_cleaned_rows += chunk.shape[0]
        print(f"✅ 块{chunk_num}清洗完成 → 累计{total_cleaned_rows}行 → 已写入临时文件")
    
    print(f"\n📊 清洗完成 → 总行数：{total_cleaned_rows}")
    print(f"✅ 步骤2完成：特征/标签已落地到临时文件，内存已释放")
    return X_temp_path, y_temp_path

def finalize_results(X_temp_path: str, y_temp_path: str):
    """
    步骤3：将临时文件移动到最终输出目录（可选分块复制）
    """
    print("\n" + "="*60)
    print("🚀 步骤3/3：生成最终结果文件")
    print("="*60)
    
    # 1. 复制合并后的原始文件到最终目录
    merged_final_path = os.path.join(OUTPUT_DIR, MERGED_FILE_NAME)
    # 分块复制（避免一次性读取）
    chunk_iter = pd.read_csv(
        os.path.join(TEMP_DIR, "merged_raw_temp.csv"),
        encoding=ENCODING,
        chunksize=CHUNK_SIZE
    )
    for i, chunk in enumerate(chunk_iter):
        header = (i == 0)
        chunk.to_csv(
            merged_final_path,
            mode='w' if i == 0 else 'a',
            header=header,
            index=False,
            encoding=ENCODING
        )
    print(f"✅ 生成最终合并文件：{merged_final_path}")
    
    # 2. 复制特征文件到最终目录
    X_final_path = os.path.join(OUTPUT_DIR, X_FILE_NAME)
    chunk_iter = pd.read_csv(X_temp_path, encoding=ENCODING, chunksize=CHUNK_SIZE)
    for i, chunk in enumerate(chunk_iter):
        header = (i == 0)
        chunk.to_csv(
            X_final_path,
            mode='w' if i == 0 else 'a',
            header=header,
            index=False,
            encoding=ENCODING
        )
    print(f"✅ 生成最终特征文件：{X_final_path}")
    
    # 3. 复制标签文件到最终目录
    y_final_path = os.path.join(OUTPUT_DIR, Y_FILE_NAME)
    chunk_iter = pd.read_csv(y_temp_path, encoding=ENCODING, chunksize=CHUNK_SIZE)
    for i, chunk in enumerate(chunk_iter):
        header = (i == 0)
        chunk.to_csv(
            y_final_path,
            mode='w' if i == 0 else 'a',
            header=header,
            index=False,
            encoding=ENCODING
        )
    print(f"✅ 生成最终标签文件：{y_final_path}")
    
    # 可选：清理临时文件
    # import shutil
    # shutil.rmtree(TEMP_DIR)
    
    print(f"\n🎉 所有预处理完成！最终文件已保存到：{OUTPUT_DIR}")
    print(f"📌 关键说明：")
    print(f"   - 全程分块处理，无完整数据缓存到内存")
    print(f"   - {X_FILE_NAME}：仅数值特征，可直接用于模型训练/预测")
    print(f"   - {Y_FILE_NAME}：标签已编码为0（正常）/1（攻击）")

def main():
    """一站式运行：分块合并落地→分块清洗落地→生成最终文件"""
    try:
        # 初始化目录
        init_directories()
        
        # 步骤1：分块合并原始文件，直接落地到临时文件
        merged_temp_path = merge_raw_files_to_disk()
        
        # 步骤2：分块清洗数据，落地特征/标签临时文件
        X_temp_path, y_temp_path = clean_data_from_disk(merged_temp_path)
        
        # 步骤3：生成最终结果文件
        finalize_results(X_temp_path, y_temp_path)
        
        print("\n" + "="*60)
        print("🏁 数据集预处理全流程完成（极致内存优化版）！")
        print("="*60)
    except Exception as e:
        print(f"\n❌ 预处理失败：{e}")
        exit(1)

if __name__ == "__main__":
    main()