import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os
import warnings
warnings.filterwarnings('ignore')

# === 配置项 ===
DATA_PATH = 'datasets/cicids2017-1.csv'
CHUNK_SIZE = 100000  # 每次读取10万行（可根据内存调整，内存小就调小）
ENCODING = 'ISO-8859-1'
OUTPUT_X_PATH = 'datasets/X.csv'
OUTPUT_Y_PATH = 'datasets/y.csv'

def get_column_names():
    """
    先读取第一行获取列名（仅读表头，不加载数据），避免分块时重复处理列名
    """
    try:
        # 只读取1行获取列名
        df_header = pd.read_csv(
            DATA_PATH,
            encoding=ENCODING,
            sep=None,
            engine='python',
            nrows=1  # 仅读第一行
        )
        # 清洗列名（去空格）
        df_header.columns = df_header.columns.str.strip()
        return df_header.columns.tolist()
    except Exception as e:
        raise ValueError(f"获取列名失败：{e}")

def fit_label_encoder():
    """
    先遍历所有数据获取Label列的所有类别（仅读Label列，节省内存），用于统一编码
    避免分块编码时类别不一致的问题
    """
    print("🔍 正在扫描Label列的所有类别...")
    le = LabelEncoder()
    all_labels = []
    
    # 分块读取仅Label列
    for chunk in pd.read_csv(
        DATA_PATH,
        encoding=ENCODING,
        sep=None,
        engine='python',
        on_bad_lines='skip',
        chunksize=CHUNK_SIZE,
        usecols=['Label']  # 只读取Label列，大幅减少内存占用
    ):
        # 清洗列名（防止列名带空格）
        chunk.columns = chunk.columns.str.strip()
        # 去除缺失值并收集标签
        chunk = chunk.dropna(subset=['Label'])
        all_labels.extend(chunk['Label'].astype(str).tolist())
    
    # 拟合编码器（获取所有唯一标签）
    le.fit(all_labels)
    print(f"📊 检测到Label类别：{list(le.classes_)}")
    return le

def process_and_save_data(columns, le):
    """
    分块处理数据并追加写入文件
    """
    # 先删除原有输出文件（避免追加重复）
    for path in [OUTPUT_X_PATH, OUTPUT_Y_PATH]:
        if os.path.exists(path):
            os.remove(path)
    
    total_rows = 0
    total_clean_rows = 0
    header_written = False  # 标记是否已写入表头
    
    print(f"\n🚀 开始分块处理数据（每次处理{CHUNK_SIZE}行）...")
    for idx, chunk in enumerate(pd.read_csv(
        DATA_PATH,
        encoding=ENCODING,
        sep=None,
        engine='python',
        on_bad_lines='skip',
        chunksize=CHUNK_SIZE,
        names=columns,  # 指定列名（避免分块时自动生成列名）
        header=0  # 第一行是表头
    ), 1):
        # === 步骤1：清洗列名（和表头保持一致） ===
        chunk.columns = chunk.columns.str.strip()
        
        # === 步骤2：删除缺失值行 ===
        chunk = chunk.dropna()
        if chunk.empty:
            print(f"⚠️ 第{idx}块数据为空，跳过")
            continue
        
        # === 步骤3：检查Label列是否存在 ===
        if 'Label' not in chunk.columns:
            raise ValueError(f"第{idx}块数据中未找到Label列")
        
        # === 步骤4：标签编码（使用预拟合的编码器） ===
        chunk['Label'] = le.transform(chunk['Label'].astype(str))
        
        # === 步骤5：拆分X和y ===
        X_chunk = chunk.drop(columns=['Label'])
        y_chunk = chunk[['Label']]
        
        # === 步骤6：追加写入文件 ===
        # 第一块写入时加表头，后续块不加
        X_chunk.to_csv(
            OUTPUT_X_PATH,
            mode='a',  # 追加模式
            index=False,
            header=not header_written
        )
        y_chunk.to_csv(
            OUTPUT_Y_PATH,
            mode='a',
            index=False,
            header=not header_written
        )
        
        # 仅第一块写入表头后，后续块不再写
        if not header_written:
            header_written = True
        
        # === 统计信息 ===
        total_rows += CHUNK_SIZE
        total_clean_rows += len(chunk)
        print(f"✅ 完成第{idx}块处理 | 累计处理行数：{total_rows:,} | 有效行数：{total_clean_rows:,}")
    
    return total_clean_rows

if __name__ == "__main__":
    try:
        # 创建输出目录
        os.makedirs('datasets', exist_ok=True)
        
        # 步骤1：获取列名
        print("📌 第一步：获取文件列名...")
        columns = get_column_names()
        print(f"📋 数据集列名：{columns}")
        
        # 检查Label列是否存在
        if 'Label' not in columns:
            raise ValueError("❌ 数据集列中未找到'Label'列")
        
        # 步骤2：预拟合Label编码器（保证编码一致）
        le = fit_label_encoder()
        
        # 步骤3：分块处理并保存数据
        total_clean_rows = process_and_save_data(columns, le)
        
        # 最终验证
        print("\n" + "="*50)
        print(f"🎉 预处理完成！")
        print(f"📊 最终有效数据行数：{total_clean_rows:,}")
        print(f"💾 X文件路径：{OUTPUT_X_PATH}")
        print(f"💾 y文件路径：{OUTPUT_Y_PATH}")
        print(f"🏷️  Label编码映射：{dict(zip(le.classes_, le.transform(le.classes_)))}")
        
    except Exception as e:
        print(f"\n❌ 预处理失败：{e}")