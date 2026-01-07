import os
import csv

# 定义两个目标目录和输出文件名
GeneratedLabelledFlows = "datasets/CSVs/GeneratedLabelledFlows/"
MachineLearningCSV = "datasets/CSVs/MachineLearningCSV/"
output_file1 = "datasets/cicids2017-1.csv"  # GeneratedLabelledFlows 目录合并后的文件
output_file2 = "datasets/cicids2017-2.csv"  # MachineLearningCSV 目录合并后的文件

def merge_csv_files(input_dir, output_file):
    """
    合并指定目录下的所有 CSV 文件为单个文件（仅保留一份表头）
    :param input_dir: 待合并的 CSV 文件所在目录
    :param output_file: 合并后的输出文件路径
    """
    # 检查输入目录是否存在
    if not os.path.isdir(input_dir):
        print(f"错误：目录 {input_dir} 不存在！")
        return False
    
    # 获取目录下所有 CSV 文件（仅 .csv 后缀）
    csv_files = [f for f in os.listdir(input_dir) 
                 if f.lower().endswith('.csv') and os.path.isfile(os.path.join(input_dir, f))]
    
    if not csv_files:
        print(f"警告：目录 {input_dir} 下未找到任何 CSV 文件！")
        return False
    
    # 记录是否已写入表头（确保仅写一次）
    header_written = False
    total_rows = 0  # 统计合并的总行数（不含表头）
    
    try:
        # 以追加+写入模式打开输出文件（覆盖原有内容）
        with open(output_file, 'w', encoding='utf-8', newline='') as out_f:
            csv_writer = csv.writer(out_f)
            
            # 遍历每个 CSV 文件并合并
            for idx, csv_file in enumerate(csv_files, 1):
                file_path = os.path.join(input_dir, csv_file)
                print(f"正在处理 [{idx}/{len(csv_files)}]：{csv_file}")
                
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as in_f:
                        csv_reader = csv.reader(in_f)
                        # 读取表头
                        header = next(csv_reader, [])
                        # 去除表头空白字符
                        header = [h.strip() for h in header if h.strip()]
                        
                        # 第一次处理文件时写入表头
                        if not header_written and header:
                            csv_writer.writerow(header)
                            header_written = True
                        
                        # 写入当前文件的所有数据行
                        row_count = 0
                        for row in csv_reader:
                            # 过滤空行（避免无效数据）
                            if row and any([cell.strip() for cell in row]):
                                csv_writer.writerow(row)
                                row_count += 1
                                total_rows += 1
                        
                        print(f"  - 写入 {row_count} 行数据")
                
                except Exception as e:
                    print(f"  ! 处理文件 {csv_file} 失败：{e}，跳过该文件")
        
        print(f"\n✅ 合并完成！")
        print(f"   输入目录：{input_dir}")
        print(f"   输出文件：{output_file}")
        print(f"   处理文件数：{len(csv_files)}")
        print(f"   合并总行数（不含表头）：{total_rows}\n")
        return True
    
    except Exception as e:
        print(f"合并过程出错：{e}")
        return False

# 主执行逻辑
if __name__ == "__main__":
    # 合并第一个目录的文件
    print("="*50)
    print("开始合并 GeneratedLabelledFlows 目录下的文件...")
    merge_csv_files(GeneratedLabelledFlows, output_file1)
    
    # 合并第二个目录的文件
    print("="*50)
    print("开始合并 MachineLearningCSV 目录下的文件...")
    merge_csv_files(MachineLearningCSV, output_file2)
    
    print("="*50)
    print("所有合并任务执行完毕！")