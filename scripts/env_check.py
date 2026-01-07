#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
项目环境检测脚本
检测内容：依赖包、关键目录、核心文件、模型/数据集完整性
适配结构：dashboard已移入scripts目录
"""

import os
import sys
import importlib
from typing import List, Dict

# ===================== 项目核心配置（根据实际情况调整） =====================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # 项目根目录
REQUIRED_PACKAGES = [
    "pandas", "numpy", "sklearn", "joblib", "streamlit", "unicodedata2"  # 核心依赖
]
REQUIRED_DIRS = [
    os.path.join(PROJECT_ROOT, "scripts"),          # 脚本目录
    os.path.join(PROJECT_ROOT, "datasets"),         # 处理后数据集目录
    os.path.join(PROJECT_ROOT, "models")            # 模型目录
]
REQUIRED_SCRIPTS = [
    os.path.join(PROJECT_ROOT, "scripts/dataset_preprocess.py"),  # 数据预处理脚本
    os.path.join(PROJECT_ROOT, "scripts/dashboard.py"),      # dashboard主程序
    os.path.join(PROJECT_ROOT, "scripts/env_check.py")           # 环境检测脚本自身
]
OPTIONAL_FILES = {
    "模型文件": os.path.join(PROJECT_ROOT, "models/rf_model.joblib"),
    "处理后数据集": os.path.join(PROJECT_ROOT, "datasets/cicids2017-1.csv"),
    "特征集X": os.path.join(PROJECT_ROOT, "datasets/X.csv"),
    "标签集Y": os.path.join(PROJECT_ROOT, "datasets/y.csv"),
}
# ============================================================================

def check_packages(packages: List[str]) -> Dict[str, bool]:
    """检测依赖包是否安装"""
    print("="*60)
    print("🔍 步骤1/4：检测核心依赖包")
    print("="*60)
    
    package_status = {}
    for pkg in packages:
        try:
            # 特殊处理：unicodedata2兼容unicodedata
            if pkg == "unicodedata2":
                importlib.import_module("unicodedata")
                package_status[pkg] = True
            else:
                importlib.import_module(pkg)
            package_status[pkg] = True
            print(f"✅ {pkg} - 已安装")
        except ImportError:
            package_status[pkg] = False
            print(f"❌ {pkg} - 未安装")
    return package_status

def check_directories(dirs: List[str]) -> Dict[str, bool]:
    """检测关键目录是否存在"""
    print("\n" + "="*60)
    print("🔍 步骤2/4：检测关键目录")
    print("="*60)
    
    dir_status = {}
    for dir_path in dirs:
        if os.path.exists(dir_path) and os.path.isdir(dir_path):
            dir_status[dir_path] = True
            print(f"✅ {dir_path} - 目录存在")
        else:
            dir_status[dir_path] = False
            print(f"❌ {dir_path} - 目录缺失（将自动创建）")
            # 自动创建缺失目录
            os.makedirs(dir_path, exist_ok=True)
            print(f"📌 已自动创建目录：{dir_path}")
    return dir_status

def check_scripts(scripts: List[str]) -> Dict[str, bool]:
    """检测核心脚本文件是否存在"""
    print("\n" + "="*60)
    print("🔍 步骤3/4：检测核心脚本文件")
    print("="*60)
    
    script_status = {}
    for script_path in scripts:
        if os.path.exists(script_path) and os.path.isfile(script_path):
            script_status[script_path] = True
            print(f"✅ {script_path} - 文件存在")
        else:
            script_status[script_path] = False
            print(f"❌ {script_path} - 文件缺失！请确认文件路径")
    return script_status

def check_optional_files(files: Dict[str, str]) -> Dict[str, str]:
    """检测可选文件（模型/数据集）是否存在"""
    print("\n" + "="*60)
    print("🔍 步骤4/4：检测模型/数据集文件")
    print("="*60)
    
    file_status = {}
    for desc, path in files.items():
        if desc == "原始数据文件":
            # 检测目录是否有CSV文件
            if os.path.exists(path):
                csv_files = [f for f in os.listdir(path) if f.endswith(".csv")]
                if csv_files:
                    file_status[desc] = "存在（找到{}个CSV文件）".format(len(csv_files))
                    print(f"✅ {desc} - {path} - 找到{len(csv_files)}个原始CSV文件")
                else:
                    file_status[desc] = "目录存在但无CSV文件"
                    print(f"⚠️ {desc} - {path} - 目录存在但无CSV文件")
            else:
                file_status[desc] = "目录缺失"
                print(f"❌ {desc} - {path} - 目录缺失")
        else:
            if os.path.exists(path) and os.path.isfile(path):
                file_status[desc] = "存在"
                print(f"✅ {desc} - {path} - 文件存在")
            else:
                file_status[desc] = "缺失"
                print(f"⚠️ {desc} - {path} - 文件缺失（可后续生成）")
    return file_status

def generate_next_steps(package_status: Dict[str, bool],
                        script_status: Dict[str, bool],
                        file_status: Dict[str, str]):
    """生成下一步操作指引"""
    print("\n" + "="*60)
    print("📋 下一步操作指引")
    print("="*60)
    
    # 1. 依赖包缺失处理
    missing_pkgs = [pkg for pkg, status in package_status.items() if not status]
    if missing_pkgs:
        print("\n1. 安装缺失的依赖包：")
        print(f"   uv pip install {' '.join(missing_pkgs)}")
    else:
        print("\n1. ✅ 所有依赖包已安装，无需操作")
    
    # 2. 脚本缺失处理
    missing_scripts = [script for script, status in script_status.items() if not status]
    if missing_scripts:
        print("\n2. ❌ 请补充缺失的脚本文件：")
        for script in missing_scripts:
            print(f"   - {script}")
    else:
        print("\n2. ✅ 所有核心脚本已就绪")
    
    # 3. 数据集/模型处理
    print("\n3. 数据集/模型准备：")
    raw_data_status = file_status.get("原始数据文件", "")
    if "无CSV文件" in raw_data_status:
        print("   ⚠️ 请将CICIDS2017原始CSV文件放入 raw_data 目录")
        print("   然后运行：uv run scripts/dataset_processor.py")
    elif "目录缺失" in raw_data_status:
        print("   ⚠️ raw_data目录已自动创建，请放入CICIDS2017原始CSV文件")
    else:
        print("   ✅ 目录已就绪，检查datasets/CSVs/MachineLearningCSV下是否存在对应数据集csv，数据集请下载CICIDS2017的CSVs/MachineLearningCSV")
        print("      之后可运行预处理脚本：")
        print("      uv run scripts/dataset_preprocess.py")
    
    # 4. 模型缺失处理
    model_status = file_status.get("模型文件", "")
    if model_status == "缺失":
        print("\n4. ⚠️ 模型文件缺失，可通过以下方式生成：")
        print("   - 方式1：运行预处理脚本后，使用datasets/X.csv + y.csv重新训练模型")
        print("   - 方式2：下载预训练模型放入 models 目录")
    
    # 5. 启动dashboard
    print("\n5. 启动Web界面（dashboard）：")
    print("   cd scripts/dashboard")
    print("   streamlit run app.py")

def main():
    """主函数：运行全量检测并输出指引"""
    print("🚀 开始ML-IDS项目环境检测")
    print(f"📌 项目根目录：{PROJECT_ROOT}")
    
    # 步骤1：检测依赖包
    package_status = check_packages(REQUIRED_PACKAGES)
    
    # 步骤2：检测目录（自动创建缺失目录）
    dir_status = check_directories(REQUIRED_DIRS)
    
    # 步骤3：检测核心脚本
    script_status = check_scripts(REQUIRED_SCRIPTS)
    
    # 步骤4：检测可选文件
    file_status = check_optional_files(OPTIONAL_FILES)
    
    # 生成下一步指引
    generate_next_steps(package_status, script_status, file_status)
    
    print("\n" + "="*60)
    print("🏁 环境检测完成！请根据指引完成后续操作")
    print("="*60)

if __name__ == "__main__":
    main()