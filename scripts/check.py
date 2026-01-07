import pandas as pd
import joblib
import numpy as np
import re
import unicodedata
import warnings
warnings.filterwarnings('ignore')

# === 配置项 ===
DATASET = "datasets/cicids2017-1.csv"
WEIGHT_PATH = "models/rf_model.joblib"
ENCODING = 'ISO-8859-1'

def clean_invisible_chars(feat_name):
    """
    清理特征名中的隐形字符（核心！解决空格/编码差异）
    - 统一所有空格为普通空格
    - 去除控制字符、不可见字符
    - 标准化unicode编码
    """
    if pd.isna(feat_name):
        return "unknown"
    # 1. 标准化unicode（消除全角/半角、不同编码的空格）
    feat_name = unicodedata.normalize('NFKC', feat_name)
    # 2. 替换所有空白字符（全角空格、制表符、换行符）为普通空格
    feat_name = re.sub(r'\s+', ' ', feat_name)
    # 3. 去除控制字符（\x00-\x1f, \x7f）
    feat_name = re.sub(r'[\x00-\x1f\x7f]', '', feat_name)
    # 4. 去首尾空格，确保只有单个普通空格分隔
    feat_name = feat_name.strip()
    return feat_name

def load_model_and_get_raw_feats():
    """加载模型，提取训练时的原始特征名（保留原始编码/空格）"""
    print(f"🔍 加载模型并提取原始特征名...")
    try:
        model = joblib.load(WEIGHT_PATH)
        # 提取模型训练时的特征名（原始格式，不做任何修改）
        model_feats_raw = model.feature_names_in_.tolist()
        # 清理模型特征名的隐形字符（用于匹配）
        model_feats_clean = [clean_invisible_chars(f) for f in model_feats_raw]
        
        # 打印模型特征名的原始编码（定位隐形差异）
        print(f"\n📌 模型特征名原始编码（前5个）：")
        for i, feat in enumerate(model_feats_raw[:5]):
            print(f"   [{i}] {feat} → 编码：{[ord(c) for c in feat]}")
        
        model_info = {
            "model": model,
            "feats_raw": model_feats_raw,    # 模型原始特征名（必须完全匹配）
            "feats_clean": model_feats_clean, # 清理后的特征名（用于匹配数据集）
            "feat_num": len(model_feats_raw)
        }
        print(f"✅ 模型加载完成：特征数={model_info['feat_num']}")
        return model_info
    except Exception as e:
        print(f"❌ 加载模型失败：{e}")
        return None

def load_dataset_and_align_feats(model_info):
    """加载数据集，强制对齐特征名（和模型原始特征名1:1匹配）"""
    print(f"\n🔍 加载数据集并对齐特征名...")
    try:
        # 1. 加载数据集（保留原始列名，不修改）
        df = pd.read_csv(
            DATASET,
            encoding=ENCODING,
            sep=None,
            engine='python',
            on_bad_lines='skip',
            nrows=10  # 仅取10行测试
        )
        # 2. 清理数据集列名的隐形字符
        df.columns = [clean_invisible_chars(col) for col in df.columns]
        dataset_feats_clean = df.drop(columns=['Label']).columns.tolist()
        
        # 3. 建立模型特征 → 数据集特征的精准映射（按清理后的名称匹配）
        feat_map = {}  # model_feat_raw → dataset_feat
        missing_feats = []
        for m_raw, m_clean in zip(model_info['feats_raw'], model_info['feats_clean']):
            if m_clean in dataset_feats_clean:
                feat_map[m_raw] = m_clean
            else:
                missing_feats.append(m_raw)
        
        # 4. 重构测试数据：严格按模型原始特征名+顺序构建
        # - 只保留模型需要的特征
        # - 列名强制改为模型原始特征名
        # - 缺失特征用0填充
        test_data = pd.DataFrame()
        for m_feat in model_info['feats_raw']:
            if m_feat in feat_map:
                # 数据集有该特征，直接取值
                test_data[m_feat] = df[feat_map[m_feat]].iloc[0:1].values
            else:
                # 数据集无该特征，填充0
                test_data[m_feat] = 0
        
        # 清理异常值
        test_data.replace([np.inf, -np.inf], 0, inplace=True)
        test_data.fillna(0, inplace=True)
        
        # 打印对齐结果
        print(f"\n📊 特征对齐结果：")
        print(f"   - 模型特征数：{model_info['feat_num']}")
        print(f"   - 成功匹配：{len(feat_map)} 个")
        print(f"   - 缺失特征：{len(missing_feats)} 个（{missing_feats[:3]}...）")
        print(f"   - 测试数据特征名（前5个）：{test_data.columns[:5].tolist()}")
        print(f"   - 测试数据特征编码（前5个）：")
        for i, feat in enumerate(test_data.columns[:5]):
            print(f"      [{i}] {feat} → 编码：{[ord(c) for c in feat]}")
        
        return test_data
    except Exception as e:
        print(f"❌ 加载/对齐数据集失败：{e}")
        return None

def test_fixed_prediction(model, test_data):
    """测试修复后的预测（核心验证）"""
    print("\n" + "="*60)
    print("🔍 修复后预测测试")
    print("="*60)
    try:
        # 执行预测
        pred = model.predict(test_data)
        label_map = {0: 'BENIGN', 1: 'ATTACK'}
        print(f"✅ 预测成功！结果：{pred[0]} → {label_map.get(pred[0], 'Unknown')}")
        print(f"📌 测试数据前5个特征值：")
        for col in test_data.columns[:5]:
            print(f"   {col}: {test_data[col].values[0]}")
        
        # 输出解决思路
        print("\n🎉 问题已解决！核心修复逻辑：")
        print("   1. 清理特征名中的隐形字符（全角空格、控制字符等）")
        print("   2. 强制按模型原始特征名+顺序重构测试数据")
        print("   3. 缺失特征填充0，保证特征数/名称/顺序完全匹配")
    except Exception as e:
        print(f"❌ 预测仍失败：{e}")
        print("\n🔍 剩余问题排查：")
        print("   - 检查模型特征名和数据集特征名的清理后是否真的一致")
        print("   - 确认测试数据的列名和模型feature_names_in_完全相同（包括空格/大小写）")

def main():
    # 步骤1：加载模型，提取原始特征名（关键：保留原始编码）
    model_info = load_model_and_get_raw_feats()
    if not model_info:
        return
    model = model_info['model']
    
    # 步骤2：加载数据集，强制对齐特征名
    test_data = load_dataset_and_align_feats(model_info)
    if test_data is None:
        return
    
    # 步骤3：测试修复后的预测
    test_fixed_prediction(model, test_data)

if __name__ == "__main__":
    main()