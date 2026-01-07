import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import joblib
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# === 配置项（可根据内存调整） ===
# 分块大小：内存小就调小（比如8G内存设为50000），内存大可调大（200000）
CHUNK_SIZE = 100000
# 数据路径
X_PATH = 'datasets/X.csv'
Y_PATH = 'datasets/y.csv'
# 模型保存路径
MODEL_SAVE_PATH = 'models/rf_model2.joblib'
# 随机种子（保证结果可复现）
RANDOM_STATE = 42
# 新增：增量训练核心参数（修复warm_start冲突）
BASE_ESTIMATORS = 100  # 基础树数量（初始总树数）
ADD_ESTIMATORS_PER_STEP = 10  # 每次新增树数量

def load_data_in_chunks(X_path, Y_path, chunk_size):
    """
    分块加载数据，避免一次性加载爆内存
    返回：分块迭代器、数据总行数（用于后续拆分训练/测试集）
    """
    # 先获取总数据行数（仅读行数，不加载数据）
    def get_total_rows(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            return sum(1 for _ in f) - 1  # 减1是去掉表头
    
    total_rows = get_total_rows(X_path)
    print(f"📊 数据集总行数：{total_rows:,}")
    
    # 分块加载X和y（保证X和y的块对齐）
    x_chunks = pd.read_csv(
        X_path,
        chunksize=chunk_size,
        encoding='utf-8'
    )
    y_chunks = pd.read_csv(
        Y_path,
        chunksize=chunk_size,
        encoding='utf-8'
    )
    
    return zip(x_chunks, y_chunks), total_rows

def preprocess_chunk(X_chunk, y_chunk):
    """
    单块数据预处理：处理inf/NaN，保证X和y行对齐
    """
    # 替换inf/-inf为NaN
    X_chunk.replace([np.inf, -np.inf], np.nan, inplace=True)
    # 删除NaN行
    X_chunk.dropna(inplace=True)
    # 同步y的行（只保留X中非NaN的行）
    y_chunk = y_chunk.loc[X_chunk.index].squeeze()
    y_chunk.dropna(inplace=True)
    # 再次同步X（防止y删了之后X还有多余行）
    X_chunk = X_chunk.loc[y_chunk.index]
    
    return X_chunk, y_chunk

def train_rf_incremental(chunk_iterator, test_size=0.2):
    """
    增量训练随机森林（分块训练，降低内存占用）
    核心修复：warm_start=True时，n_estimators必须是递增的总树数，不能回退
    """
    # 初始化随机森林模型（开启warm_start，支持增量训练）
    model = RandomForestClassifier(
        n_estimators=BASE_ESTIMATORS,  # 初始总树数（固定基础值）
        random_state=RANDOM_STATE,
        warm_start=True,   # 关键：允许增量添加树
        n_jobs=-1,         # 用所有CPU核心（加速训练，不增加内存）
        max_depth=20,      # 限制树深度（减少内存占用，防止过拟合）
        min_samples_split=5,  # 最小分裂样本数（减少内存）
        min_samples_leaf=2    # 最小叶节点样本数（减少内存）
    )
    
    # 用于存储测试集（只抽取一次，避免重复）
    X_test = None
    Y_test = None
    is_first_chunk = True
    current_total_estimators = BASE_ESTIMATORS  # 跟踪当前总树数（核心修复）
    
    print("\n🚀 开始分块训练模型...")
    for idx, (X_chunk, Y_chunk) in enumerate(chunk_iterator, 1):
        print(f"\n处理第 {idx} 块数据（{CHUNK_SIZE:,} 行）...")
        
        # 预处理当前块
        X_chunk, Y_chunk = preprocess_chunk(X_chunk, Y_chunk)
        if X_chunk.empty or Y_chunk.empty:
            print(f"第 {idx} 块数据预处理后为空，跳过")
            continue
        
        # 第一块数据：拆分训练/测试集（测试集只抽一次，保证评估准确）
        if is_first_chunk:
            X_train_chunk, X_test, Y_train_chunk, Y_test = train_test_split(
                X_chunk, Y_chunk, test_size=test_size, random_state=RANDOM_STATE
            )
            is_first_chunk = False
            # 第一块：直接训练基础树数
            model.fit(X_train_chunk, Y_train_chunk)
            print(f"第 {idx} 块训练完成，当前模型树数量：{model.n_estimators}")
        else:
            # 后续块：增量添加树（核心修复：只递增，不回退）
            X_train_chunk, Y_train_chunk = X_chunk, Y_chunk
            # 每次新增10棵树，总树数持续递增
            current_total_estimators += ADD_ESTIMATORS_PER_STEP
            model.n_estimators = current_total_estimators
            model.fit(X_train_chunk, Y_train_chunk)
            print(f"第 {idx} 块训练完成，当前模型树数量：{model.n_estimators}")
    
    # 最终校准：不再强制回退到100（避免参数冲突），保留累计树数
    # 移除原有的强制回退逻辑（这是报错的核心原因）
    print(f"\n✅ 增量训练完成，最终模型树数量：{model.n_estimators}")
    
    return model, X_test, Y_test

def main():
    try:
        # === Step 1: 分块加载数据 ===
        chunk_iterator, total_rows = load_data_in_chunks(X_PATH, Y_PATH, CHUNK_SIZE)
        if total_rows < CHUNK_SIZE:
            print("⚠️ 数据集较小，直接全量加载训练...")
            # 数据集小的时候，直接加载（更快）
            X = pd.read_csv(X_PATH)
            y = pd.read_csv(Y_PATH).squeeze()
            # 预处理全量数据
            X.replace([np.inf, -np.inf], np.nan, inplace=True)
            X.dropna(inplace=True)
            y = y[X.index].squeeze()
            # 拆分训练/测试集
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=RANDOM_STATE
            )
            # 训练模型（全量）
            model = RandomForestClassifier(
                n_estimators=BASE_ESTIMATORS,  # 使用统一的基础树数
                random_state=RANDOM_STATE,
                n_jobs=-1,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2
            )
            model.fit(X_train, y_train)
        else:
            # === Step 2: 增量训练模型（分块） ===
            model, X_test, y_test = train_rf_incremental(chunk_iterator)
        
        print("\n✅ 模型训练完成！")
        
        # === Step 3: 模型评估 ===
        if X_test is not None and y_test is not None and len(X_test) > 0:
            y_pred = model.predict(X_test)
            print("\n📊 分类报告：\n", classification_report(y_test, y_pred))
            print(f"📉 准确率：{accuracy_score(y_test, y_pred):.4f}")
        else:
            print("⚠️ 测试集为空，跳过评估")
        
        # === Step 4: 保存模型 ===
        os.makedirs('models', exist_ok=True)
        joblib.dump(model, MODEL_SAVE_PATH)
        print(f"\n✅ 模型已保存至：{MODEL_SAVE_PATH}")
        
    except Exception as e:
        print(f"\n❌ 训练过程出错：{e}")
        # 打印详细报错信息（方便调试）
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()