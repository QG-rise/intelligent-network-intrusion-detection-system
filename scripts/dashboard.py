# dashboard.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import re
import unicodedata
import warnings
warnings.filterwarnings('ignore')

# ===================== 数据预处理函数 =====================
def clean_invisible_chars(feat_name: str) -> str:
    """清理特征名中的隐形字符/全角空格/编码异常"""
    if pd.isna(feat_name):
        return "unknown"
    feat_name = unicodedata.normalize('NFKC', feat_name)
    feat_name = re.sub(r'\s+', ' ', feat_name)
    feat_name = re.sub(r'[\x00-\x1f\x7f]', '', feat_name)
    return feat_name.strip()

def preprocess_input_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """全自动预处理上传的原始数据"""
    # 1. 清洗列名
    raw_df.columns = [clean_invisible_chars(col) for col in raw_df.columns]
    
    # 2. 处理异常值
    raw_df = raw_df.replace([np.inf, -np.inf], np.nan)
    
    # 3. 过滤非数值特征
    numeric_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
    processed_df = raw_df[numeric_cols].copy()
    
    # 4. 填充空值
    processed_df = processed_df.fillna(0)
    
    # 5. 删除Label列（预测时不需要）
    if 'Label' in processed_df.columns:
        processed_df = processed_df.drop(columns=['Label'])
    
    return processed_df

# ===================== 模型加载+主界面 =====================
@st.cache_resource
def load_model():
    """加载模型，缓存避免重复加载"""
    return joblib.load('models/rf_model.joblib')

model = load_model()
st.title("🔐 ML-Based Intrusion Detection System")
st.subheader("Upload network traffic data (CSV) and detect attacks.")
st.info("✅ 支持上传【原始未预处理】的CICIDS2017 CSV文件，系统将自动完成数据清洗和标准化！")

uploaded_file = st.file_uploader("📁 Upload CSV file (raw/preprocessed all support)", type=['csv'])

if uploaded_file is not None:
    try:
        # 1. 加载原始数据
        raw_data = pd.read_csv(uploaded_file)
        st.success(f"✅ Loaded successfully! Total data: {raw_data.shape[0]} rows, {raw_data.shape[1]} columns.")
        
        # 展示原始数据
        with st.expander("👀 View Raw Uploaded Data (First 5 Rows)"):
            st.write(raw_data.head())
        
        # 2. 预处理数据
        with st.spinner("⚙️ Running data preprocessing (cleaning/standardizing)..."):
            processed_data = preprocess_input_data(raw_data)
        st.success(f"✅ Preprocessing completed! Standardized data: {processed_data.shape[0]} rows, {processed_data.shape[1]} columns.")
        
        # 展示预处理后数据
        with st.expander("👀 View Preprocessed Data (First 5 Rows, Model Input)"):
            st.write(processed_data.head())

        # 3. 模型预测
        with st.spinner("🔍 Detecting attacks with Random Forest model..."):
            predictions = model.predict(processed_data)
            label_map = {0: 'BENIGN', 1: 'ATTACK'}
            readable_preds = [label_map.get(p, 'Unknown') for p in predictions]

        # 4. 拼接结果展示
        raw_data['Prediction'] = readable_preds
        st.subheader("📊 Final Prediction Results (With Original Data)")
        st.dataframe(raw_data, use_container_width=True)

        # 5. 统计结果 + 饼图可视化（核心修改：替换柱状图为饼图）
        st.subheader("📈 Attack Detection Summary (Pie Chart)")
        summary = raw_data['Prediction'].value_counts()
        
        # 饼图配置（自定义颜色+标签）
        fig_data = {
            'labels': summary.index.tolist(),
            'values': summary.values.tolist(),
            'colors': ['#1f77b4', '#d62728']  # 蓝色：正常，红色：攻击
        }
        
        # 绘制饼图（Streamlit原生饼图，简洁易用）
        st.plotly_chart({
            'data': [{
                'type': 'pie',
                'labels': fig_data['labels'],
                'values': fig_data['values'],
                'marker': {'colors': fig_data['colors']},
                'textinfo': 'label+percent',  # 显示标签+百分比
                'hole': 0.3,  # 环形饼图，更美观
                'showlegend': True
            }],
            'layout': {
                'title': {'text': 'Traffic Flow Distribution (BENIGN vs ATTACK)', 'font': {'size': 16}}
            }
        })
        
        # 6. 详细统计指标
        total_rows = len(raw_data)
        attack_rows = summary.get('ATTACK', 0)
        benign_rows = summary.get('BENIGN', 0)
        attack_rate = (attack_rows / total_rows) * 100 if total_rows > 0 else 0
        
        # 分栏展示指标，更清晰
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Traffic Flows", total_rows)
        with col2:
            st.metric("Detected Attack Flows", attack_rows, f"{attack_rate:.2f}%", delta_color="inverse")
        with col3:
            st.metric("Normal Traffic Flows", benign_rows, f"{100-attack_rate:.2f}%", delta_color="normal")

    except Exception as e:
        st.error(f"❌ Failed to process file: {str(e)}")
        # 调试用：打印详细报错信息
        st.exception(e)
else:
    st.info("📌 Please upload a CSV file (raw CICIDS2017 data is supported) to get started.")