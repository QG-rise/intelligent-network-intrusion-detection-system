# 智能网络入侵检测系统
一个使用机器学习技术分析CICIDS2017数据集来检测网络入侵的智能网络安全解决方案。该项目非常适合SOC分析师、安全分析师以及进入网络威胁检测领域的人员使用。

## 📌 功能特性
- 📥 解析和处理CICIDS2017数据集
- 🤖 数据预处理和机器学习模型训练（默认使用随机森林）
- 📊 通过Streamlit仪表板显示实时预测结果和指标
- 🔐 专注于安全运营中心（SOC）的实际应用

## 📁 项目结构
```
智能网络入侵检测系统/
├── datasets/
│   ├── CSVs/
│   │   ├── GeneratedLabelledFlows/
│   │   └── MachineLearningCSV/
│   ├── temp/
│   ├── X.csv
│   ├── y.csv
│   ├── cicids2017-1.csv
│   ├── cicids2017-2.csv
│   └── cicids2017.csv
├── models/
│   ├── rf_model.joblib
│   └── rf_model2.joblib
├── scripts/
│   ├── dashboard.py
│   ├── dataset_preprocess.py
│   ├── env_check.py
│   └── train_model.py
├── .gitignore
├── .python-version
├── .venv/
├── LICENSE
├── pyproject.toml
├── README.md
└── uv.lock
```

## 🛠️ 技术栈
- Python 3.x
- Pandas, Scikit-learn, Joblib
- Streamlit（用于仪表板UI）
- CICIDS2017（作为标记数据集）
- uv（用于依赖管理）

## ⚙️ 使用方法

1. **安装依赖**
   ```bash
   uv sync
   ```

2. **预处理数据集**
   ```bash
   uv run scripts/dataset_preprocess.py
   ```

3. **训练机器学习模型**
   ```bash
   uv run scripts/train_model.py
   ```

4. **启动仪表板**
   ```bash
   uv run streamlit run scripts/dashboard.py
   ```

## 📈 评估指标
- 准确率：~99.99%
- 每个类别的精确率、召回率、F1分数
- 混淆矩阵和分类报告
- 由于集成学习和特征多样性，模型在平衡和不平衡类别上表现出色

## 👨‍🏫 应用场景
- 真实SOC模拟项目
- 机器学习在安全领域的学术演示
- 入侵检测机器学习模型的基准测试

## 📌 未来规划
- 集成实时数据包捕获工具（如tcpdump或Scapy）
- 通过Docker或云平台（AWS/GCP）部署仪表板
- 使用深度学习增强（LSTM、自动编码器）
- 添加Snort日志集成以进行实时警报分析

## 📌 输出展示

*截图将在稍后上传*

## 🧪 评估与测试
运行训练和仪表板模块后，使用以下方法评估模型：
- 分类报告
- 准确率/F1分数
- 通过仪表板进行实时预测测试

## 🛡️ 安全特性与建议
- 机器学习增强的行为检测
- 模型可以扩展以下功能：
  - 在线学习能力
  - 深度异常检测（LSTM/自动编码器）
  - 使用Scapy进行实时数据包捕获
  - 基于API的日志馈送（例如ELK/Suricata集成）
  - Snort日志集成用于基于签名的检测

## 📄 许可证
MIT License