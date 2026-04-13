import pandas as pd
import os
import sys

# 读取CSV文件，注意分隔符可能是制表符\t
try:
    # 尝试自动检测分隔符
    df = pd.read_csv('/home/ubuntu/wjn/CycleNet/dataset/POWER/测光塔.csv', encoding='utf-8')
except:
    # 如果失败，尝试用制表符分隔
    df = pd.read_csv('/home/ubuntu/wjn/CycleNet/dataset/POWER/测光塔.csv', sep='\t', encoding='utf-8')

# 查看实际列名
print("CSV文件列名:")
print(df.columns.tolist())
print("\n前几行数据:")
print(df.head())

# 确认"光伏气象站ID"列是否存在
if '光伏气象站ID' in df.columns:
    print(f"\n找到'光伏气象站ID'列，共有 {df['光伏气象站ID'].nunique()} 个不同的光伏气象站ID")
    
    # 确保输出目录存在
    output_dir = 'split_files_by_tower_light'
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取光伏气象站ID的唯一值
    unique_values = df['光伏气象站ID'].unique()
    
    # 根据每个光伏气象站ID创建对应的CSV文件
    file_count = 0
    for value in unique_values:
        # 过滤出光伏气象站ID等于当前值的数据
        subset = df[df['光伏气象站ID'] == value]
        
        # 处理文件名中的非法字符
        safe_filename = str(value).strip()
        # 替换常见非法字符
        for char in ['/', '\\', ':', '*', '?', '"', '<', '>', '|']:
            safe_filename = safe_filename.replace(char, '_')
        
        # 保存为CSV文件
        file_path = os.path.join(output_dir, f'{safe_filename}.csv')
        subset.to_csv(file_path, index=False, encoding='utf-8-sig')
        file_count += 1
        print(f'已保存: {file_path} (共 {len(subset)} 行)')
    
    print(f'\n处理完成！共生成 {file_count} 个文件，保存在 {output_dir} 目录中。')
    
    # 显示统计信息
    print('\n统计信息:')
    for value in unique_values:
        count = len(df[df['光伏气象站ID'] == value])
        print(f"光伏气象站ID '{value}': {count} 行数据")
    
else:
    print("错误：未找到'光伏气象站ID'列")
    print("可用的列名:", df.columns.tolist())