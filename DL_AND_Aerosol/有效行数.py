import torch
import numpy as np

try:
    # 使用PyTorch加载文件
    data = torch.load('/data2/jjxiong/TF_GC_inputdata/train_var1/train_data_exp2.pt')
    print(f"PyTorch加载成功，数据类型: {type(data)}")
    
    # 检查数据结构
    if isinstance(data, dict):
        print("字典键:", list(data.keys()))
        if 'target' in data:
            target = data['target']
            print(f"找到target，类型: {type(target)}, 形状: {target.shape}")
            
            # 转换为numpy进行统计
            if hasattr(target, 'numpy'):
                target_np = target.numpy()
            else:
                target_np = np.array(target)
                
            print(f"转换为numpy后的形状: {target_np.shape}")
            
            # 统计不含NaN的行数
            non_nan_rows = np.sum(~np.isnan(target_np).any(axis=1))
            total_rows = target_np.shape[0]
            
            print(f"\n=== 整体统计结果 ===")
            print(f"总行数: {total_rows}")
            print(f"不含NaN的行数: {non_nan_rows}")
            print(f"含有NaN的行数: {total_rows - non_nan_rows}")
            print(f"不含NaN的行数占比: {non_nan_rows/total_rows:.4f} ({non_nan_rows/total_rows*100:.2f}%)")
            
            # ========== 新增：详细分析NaN在各列的分布 ==========
            print(f"\n=== NaN在各列的详细分布 ===")
            
            # 计算每列的NaN数量
            nan_per_column = np.isnan(target_np).sum(axis=0)
            total_per_column = target_np.shape[0]
            
            print(f"{'列索引':<8} {'NaN数量':<10} {'NaN比例':<12} {'数据类型':<15}")
            print("-" * 50)
            
            for col_idx in range(target_np.shape[1]):
                nan_count = nan_per_column[col_idx]
                nan_ratio = nan_count / total_per_column
                dtype = target_np[:, col_idx].dtype
                print(f"{col_idx:<8} {nan_count:<10} {nan_ratio:<12.4f} {str(dtype):<15}")
            
            # 找出NaN最多的列
            max_nan_col = np.argmax(nan_per_column)
            max_nan_count = nan_per_column[max_nan_col]
            print(f"\nNaN最多的列: 第{max_nan_col}列，有{max_nan_count}个NaN ({max_nan_count/total_per_column*100:.2f}%)")
            
            # 找出完全无NaN的列
            zero_nan_cols = np.where(nan_per_column == 0)[0]
            print(f"完全无NaN的列: {zero_nan_cols.tolist()} (共{len(zero_nan_cols)}列)")
            
            # 分析NaN的组合模式
            print(f"\n=== NaN组合模式分析 ===")
            
            # 获取每行的NaN位置
            nan_mask = np.isnan(target_np)
            nan_positions_per_row = [np.where(nan_mask[i])[0] for i in range(total_rows)]
            
            # 统计不同的NaN模式
            from collections import Counter
            nan_patterns = Counter([tuple(pos) for pos in nan_positions_per_row if len(pos) > 0])
            
            print(f"发现 {len(nan_patterns)} 种不同的NaN分布模式:")
            print(f"{'出现次数':<10} {'NaN列位置':<30} {'影响行数占比':<15}")
            print("-" * 60)
            
            for pattern, count in nan_patterns.most_common(10):  # 显示前10种常见模式
                pattern_str = str(pattern) if pattern else "无NaN"
                ratio = count / total_rows
                print(f"{count:<10} {pattern_str:<30} {ratio:<15.4f}")
            
            if len(nan_patterns) > 10:
                print(f"... 还有 {len(nan_patterns) - 10} 种其他模式")
            
            # 分析哪些列经常同时出现NaN
            print(f"\n=== NaN列关联分析 ===")
            nan_correlation = np.zeros((target_np.shape[1], target_np.shape[1]))
            for i in range(total_rows):
                nan_cols = np.where(nan_mask[i])[0]
                for col1 in nan_cols:
                    for col2 in nan_cols:
                        if col1 != col2:
                            nan_correlation[col1, col2] += 1
            
            # 找出关联最强的列对
            strong_pairs = []
            for i in range(target_np.shape[1]):
                for j in range(i+1, target_np.shape[1]):
                    if nan_correlation[i, j] > 0:
                        strong_pairs.append((i, j, nan_correlation[i, j]))
            
            strong_pairs.sort(key=lambda x: x[2], reverse=True)
            
            if strong_pairs:
                print("关联最强的NaN列对 (经常同时出现NaN):")
                for col1, col2, count in strong_pairs[:5]:  # 显示前5对
                    ratio = count / min(nan_per_column[col1], nan_per_column[col2])
                    print(f"  列{col1} & 列{col2}: 同时出现{count}次, 共现率: {ratio:.4f}")
            else:
                print("未发现明显的NaN列关联模式")
                
        else:
            print("未找到'target'键，显示所有内容:")
            for key, value in data.items():
                if hasattr(value, 'shape'):
                    print(f"  {key}: {type(value)}, 形状: {value.shape}")
                else:
                    print(f"  {key}: {type(value)}")
                    
    elif hasattr(data, 'shape'):
        print(f"数据形状: {data.shape}")
        target = data
        # 转换为numpy进行统计
        if hasattr(target, 'numpy'):
            target_np = target.numpy()
        else:
            target_np = np.array(target)
            
        # 统计不含NaN的行数
        non_nan_rows = np.sum(~np.isnan(target_np).any(axis=1))
        total_rows = target_np.shape[0]
        
        print(f"\n=== 统计结果 ===")
        print(f"总行数: {total_rows}")
        print(f"不含NaN的行数: {non_nan_rows}")
        print(f"含有NaN的行数: {total_rows - non_nan_rows}")
        print(f"不含NaN的行数占比: {non_nan_rows/total_rows:.4f} ({non_nan_rows/total_rows*100:.2f}%)")
        
        # 同样添加详细的NaN分布分析
        print(f"\n=== NaN在各列的详细分布 ===")
        nan_per_column = np.isnan(target_np).sum(axis=0)
        for col_idx in range(target_np.shape[1]):
            nan_count = nan_per_column[col_idx]
            nan_ratio = nan_count / total_rows
            print(f"第{col_idx}列: {nan_count}个NaN ({nan_ratio:.4f})")
        
    else:
        print(f"未知数据类型: {type(data)}")
        
except Exception as e:
    print(f"PyTorch加载失败: {e}")
    import traceback
    traceback.print_exc()