import os

# 你的日志目录
log_dir = "/home/ubuntu/wjn/CycleNet/logs/traffic/CycleMultiGate/720"

best_file = None
best_mse = None
best_mae = None
best_sum = float('inf')

def parse_last_line(line):
    """
    解析 "mse:0.428, mae:0.432" 字符串
    返回 mse, mae 两个浮点数
    """
    line = line.strip()
    try:
        parts = line.split(',')
        mse = float(parts[0].split(':')[1])
        mae = float(parts[1].split(':')[1])
        return mse, mae
    except Exception as e:
        print("解析失败:", line, e)
        return None, None

# 遍历日志目录
for fname in os.listdir(log_dir):
    if not fname.endswith(".log"):
        continue  # 跳过非log文件
    
    fpath = os.path.join(log_dir, fname)
    try:
        with open(fpath, "r") as f:
            lines = f.readlines()
        
        if not lines:
            continue
        
        last_line = lines[-1]
        mse, mae = parse_last_line(last_line)

        if mse is None:
            continue

        total = mse + mae

        # 判断最优
        if total < best_sum:
            best_sum = total
            best_file = fname
            best_mse = mse
            best_mae = mae

    except Exception as e:
        print("读取失败:", fpath, e)

print("========== 最优结果 ==========")
print("最佳文件名:", best_file)
print("最佳 mse:", best_mse)
print("最佳 mae:", best_mae)
print("最佳 mse+mae:", best_sum)
