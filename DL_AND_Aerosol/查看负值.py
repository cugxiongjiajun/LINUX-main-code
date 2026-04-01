import torch
import numpy as np
from scipy import stats

try:
    # 使用PyTorch加载文件
    data = torch.load('/data2/jjxiong/TF_GC_inputdata/train_var2/full_data_exp23.pt', weights_only=False)
    print(f"PyTorch加载成功，数据类型: {type(data)}")
    
    # 提取所有需要的变量
    target = data['target']
    height_value = data['height_value']
    daynight = data['daynight']
    mask = data['mask']
    
    print('targe最大值:',np.nanmax(target))
    print('targe最小值:',np.nanmin(target))
    print(f"target形状: {target.shape}")
    print(f"height_value形状: {height_value.shape}")
    print(f"daynight形状: {daynight.shape}")
    print(f"mask形状: {mask.shape}")
    
    # 转换为numpy
    target_np = target.numpy() if hasattr(target, 'numpy') else np.array(target)
    height_np = height_value.numpy() if hasattr(height_value, 'numpy') else np.array(height_value)
    daynight_np = daynight.numpy() if hasattr(daynight, 'numpy') else np.array(daynight)
    mask_np = mask.numpy() if hasattr(mask, 'numpy') else np.array(mask)
    
    print(f"\n数据维度: {target_np.shape[0]} 行, {target_np.shape[1]} 列")
    
    # 重塑数组以确保维度匹配
    # height_value是 (77389, 23, 1)，需要压缩为 (77389, 23)
    if height_np.ndim == 3:
        height_np = height_np.squeeze(-1)  # 移除最后一个维度
        print(f"压缩后高度形状: {height_np.shape}")
    
    # daynight是 (77389, 1)，需要扩展为 (77389, 23)
    if daynight_np.ndim == 2 and daynight_np.shape[1] == 1:
        daynight_expanded = np.repeat(daynight_np, target_np.shape[1], axis=1)
        print(f"扩展后昼夜形状: {daynight_expanded.shape}")
    else:
        daynight_expanded = daynight_np
    
    # mask已经是 (77389, 23)，不需要扩展
    mask_expanded = mask_np
    
    # 基本统计
    nan_mask = np.isnan(target_np)
    valid_mask = ~nan_mask & mask_expanded  # 有效且未被mask的数据
    
    print(f"\n=== 基本统计 ===")
    print(f"总数据点: {target_np.size}")
    print(f"有效数据点: {np.sum(valid_mask)}")
    print(f"NaN数据点: {np.sum(nan_mask)}")
    print(f"被mask数据点: {np.sum(~mask_expanded)}")
    
    # 获取所有有效值及其对应的高度和昼夜信息
    valid_values = target_np[valid_mask]
    valid_heights = height_np[valid_mask]
    valid_daynight = daynight_expanded[valid_mask]
    
    print(f"有效值数量: {len(valid_values)}")
    print(f"有效高度数量: {len(valid_heights)}")
    print(f"有效昼夜信息数量: {len(valid_daynight)}")
    

    # ========== 新增：统计有负值的行信息 ==========
    print(f"\n=== 有负值的行统计 ===")  

    # 按行检查是否有负值 (考虑mask和NaN)
    has_neg_per_row = np.zeros(target_np.shape[0], dtype=bool)
    neg_count_per_row = np.zeros(target_np.shape[0], dtype=int) 

    for i in range(target_np.shape[0]):
        # 获取当前行的有效数据（非NaN且未被mask）
        row_valid_mask = valid_mask[i]  # valid_mask已经包含了~nan_mask & mask_expanded
        row_values = target_np[i][row_valid_mask]
        
        # 检查是否有负值
        if len(row_values) > 0:
            has_neg = np.any(row_values < 0)
            neg_count = np.sum(row_values < 0)
            
            has_neg_per_row[i] = has_neg
            neg_count_per_row[i] = neg_count    

    # 统计有负值的行
    rows_with_neg = np.sum(has_neg_per_row)
    total_rows = target_np.shape[0] 

    print(f"总行数: {total_rows}")
    print(f"有负值的行数: {rows_with_neg} ({rows_with_neg/total_rows*100:.2f}%)")
    print(f"无负值的行数: {total_rows - rows_with_neg} ({(total_rows - rows_with_neg)/total_rows*100:.2f}%)")   

    # 统计有负值的行中的负值数量
    if rows_with_neg > 0:
        neg_counts_in_neg_rows = neg_count_per_row[has_neg_per_row]
        
        print(f"\n有负值的行中负值数量统计:")
        print(f"总负值数量: {np.sum(neg_counts_in_neg_rows)}")
        print(f"平均每行负值数量: {np.mean(neg_counts_in_neg_rows):.2f}")
        print(f"每行负值数量中位数: {np.median(neg_counts_in_neg_rows):.2f}")
        print(f"每行负值数量标准差: {np.std(neg_counts_in_neg_rows):.2f}")
        print(f"每行最小负值数量: {np.min(neg_counts_in_neg_rows)}")
        print(f"每行最大负值数量: {np.max(neg_counts_in_neg_rows)}")
        
        # 负值数量分布
        unique_counts, count_freq = np.unique(neg_counts_in_neg_rows, return_counts=True)
        print(f"\n负值数量分布:")
        for count, freq in zip(unique_counts, count_freq):
            percentage = freq / len(neg_counts_in_neg_rows) * 100
            print(f"  有 {count} 个负值的行: {freq} 行 ({percentage:.1f}%)")
        
        # 负值比例统计（负值数量/该行有效数据点数量）
        neg_ratio_per_row = []
        for i in range(target_np.shape[0]):
            if has_neg_per_row[i]:
                row_valid_mask = valid_mask[i]
                total_valid_in_row = np.sum(row_valid_mask)
                if total_valid_in_row > 0:
                    ratio = neg_count_per_row[i] / total_valid_in_row
                    neg_ratio_per_row.append(ratio)
        
        if neg_ratio_per_row:
            neg_ratio_per_row = np.array(neg_ratio_per_row)
            print(f"\n有负值的行中负值比例统计:")
            print(f"平均负值比例: {np.mean(neg_ratio_per_row)*100:.2f}%")
            print(f"负值比例中位数: {np.median(neg_ratio_per_row)*100:.2f}%")
            print(f"最小负值比例: {np.min(neg_ratio_per_row)*100:.2f}%")
            print(f"最大负值比例: {np.max(neg_ratio_per_row)*100:.2f}%")
            
            # 负值比例分布
            ratio_bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            ratio_hist, _ = np.histogram(neg_ratio_per_row, bins=ratio_bins)
            print(f"\n负值比例分布:")
            for i in range(len(ratio_bins)-1):
                count = ratio_hist[i]
                if count > 0:
                    percentage = count / len(neg_ratio_per_row) * 100
                    print(f"  负值比例 {ratio_bins[i]*100:.0f}%-{ratio_bins[i+1]*100:.0f}%: {count} 行 ({percentage:.1f}%)")
    else:
        print("没有发现包含负值的行")

    # ========== 分析负值在高度层的分布 ==========
    print(f"\n=== 负值在高度层的分布 ===")
    
    # 统计正值和负值
    negative_mask = valid_values < 0
    positive_mask = valid_values > 0
    zero_mask = valid_values == 0
    
    negative_values = valid_values[negative_mask]
    negative_heights = valid_heights[negative_mask]
    
    print(f"总有效值: {len(valid_values)}")
    print(f"负值数量: {len(negative_values)} ({len(negative_values)/len(valid_values)*100:.2f}%)")
    print(f"正值数量: {len(valid_values[positive_mask])} ({len(valid_values[positive_mask])/len(valid_values)*100:.2f}%)")
    print(f"零值数量: {len(valid_values[zero_mask])} ({len(valid_values[zero_mask])/len(valid_values)*100:.2f}%)")
    
    if len(negative_values) > 0:
        # 分析负值在不同高度的分布
        unique_heights = np.unique(valid_heights)
        print(f"\n发现 {len(unique_heights)} 个不同高度层")
        
        print(f"\n{'高度':<12} {'总数据点':<10} {'负值数':<10} {'负值比例':<12} {'负值均值':<12}")
        print("-" * 70)
        
        height_stats = []
        for height in unique_heights:
            # 修正：直接比较高度值
            height_indices = (valid_heights == height)
            total_at_height = np.sum(height_indices)
            
            if total_at_height > 0:
                values_at_height = valid_values[height_indices]
                negative_at_height = np.sum(values_at_height < 0)
                negative_ratio = negative_at_height / total_at_height
                
                # 该高度负值的统计
                height_negative_values = values_at_height[values_at_height < 0]
                if len(height_negative_values) > 0:
                    neg_mean = np.mean(height_negative_values)
                    neg_min = np.min(height_negative_values)
                    neg_max = np.max(height_negative_values)
                else:
                    neg_mean = 0
                    neg_min = 0
                    neg_max = 0
                
                height_stats.append({
                    'height': height,
                    'total': total_at_height,
                    'negative_count': negative_at_height,
                    'negative_ratio': negative_ratio,
                    'neg_mean': neg_mean,
                    'neg_min': neg_min,
                    'neg_max': neg_max
                })
                
                print(f"{height:<12.2f} {total_at_height:<10} {negative_at_height:<10} {negative_ratio:<12.4f} {neg_mean:<12.4f}")
        
        # 找出负值比例最高的高度层
        if height_stats:
            height_stats_sorted = sorted(height_stats, key=lambda x: x['negative_ratio'], reverse=True)
            print(f"\n负值比例最高的5个高度层:")
            for i, stat in enumerate(height_stats_sorted[:5]):
                print(f"{i+1}. 高度 {stat['height']:.2f}: 负值比例 {stat['negative_ratio']:.4f} ({stat['negative_count']}/{stat['total']})")
                print(f"   负值范围: [{stat['neg_min']:.6f}, {stat['neg_max']:.6f}], 均值: {stat['neg_mean']:.6f}")
    
    # ========== 分析负值在昼夜的分布 ==========
    print(f"\n=== 负值在昼夜的分布 ===")
    
    # 昼夜统计
    daytime_mask = (valid_daynight == 1)  # 白天
    nighttime_mask = (valid_daynight == 0)  # 夜晚
    
    print(f"白天数据点: {np.sum(daytime_mask)} ({np.sum(daytime_mask)/len(valid_values)*100:.2f}%)")
    print(f"夜晚数据点: {np.sum(nighttime_mask)} ({np.sum(nighttime_mask)/len(valid_values)*100:.2f}%)")
    
    # 昼夜负值统计
    negative_daytime = np.sum(negative_mask & daytime_mask)
    negative_nighttime = np.sum(negative_mask & nighttime_mask)
    
    total_daytime = np.sum(daytime_mask)
    total_nighttime = np.sum(nighttime_mask)
    
    if total_daytime > 0:
        negative_ratio_day = negative_daytime / total_daytime
        print(f"白天负值比例: {negative_ratio_day:.4f} ({negative_daytime}/{total_daytime})")
    else:
        negative_ratio_day = 0
        print("白天无数据")
    
    if total_nighttime > 0:
        negative_ratio_night = negative_nighttime / total_nighttime
        print(f"夜晚负值比例: {negative_ratio_night:.4f} ({negative_nighttime}/{total_nighttime})")
    else:
        negative_ratio_night = 0
        print("夜晚无数据")
    
    # 昼夜负值数值统计
    if negative_daytime > 0:
        daytime_negative_values = valid_values[negative_mask & daytime_mask]
        print(f"白天负值范围: [{np.min(daytime_negative_values):.6f}, {np.max(daytime_negative_values):.6f}]")
        print(f"白天负值均值: {np.mean(daytime_negative_values):.6f}")
        print(f"白天负值标准差: {np.std(daytime_negative_values):.6f}")
    
    if negative_nighttime > 0:
        nighttime_negative_values = valid_values[negative_mask & nighttime_mask]
        print(f"夜晚负值范围: [{np.min(nighttime_negative_values):.6f}, {np.max(nighttime_negative_values):.6f}]")
        print(f"夜晚负值均值: {np.mean(nighttime_negative_values):.6f}")
        print(f"夜晚负值标准差: {np.std(nighttime_negative_values):.6f}")
    
    # ========== 结合高度和昼夜分析 ==========
    print(f"\n=== 高度与昼夜联合分析 (前10个高度层) ===")
    
    if len(negative_values) > 0 and len(unique_heights) > 0:
        print(f"\n{'高度':<12} {'昼夜':<8} {'总点数':<8} {'负值数':<8} {'负值比例':<12}")
        print("-" * 60)
        
        for height in unique_heights[:10]:  # 只显示前10个高度层
            height_indices = (valid_heights == height)
            
            if np.sum(height_indices) > 0:
                # 白天
                daytime_at_height = np.sum(height_indices & daytime_mask)
                negative_daytime_at_height = np.sum(height_indices & daytime_mask & negative_mask)
                
                # 夜晚
                nighttime_at_height = np.sum(height_indices & nighttime_mask)
                negative_nighttime_at_height = np.sum(height_indices & nighttime_mask & negative_mask)
                
                if daytime_at_height > 0:
                    ratio_day = negative_daytime_at_height / daytime_at_height
                    print(f"{height:<12.2f} {'白天':<8} {daytime_at_height:<8} {negative_daytime_at_height:<8} {ratio_day:<12.4f}")
                
                if nighttime_at_height > 0:
                    ratio_night = negative_nighttime_at_height / nighttime_at_height
                    print(f"{height:<12.2f} {'夜晚':<8} {nighttime_at_height:<8} {negative_nighttime_at_height:<8} {ratio_night:<12.4f}")
    
    # ========== 统计显著性检验 ==========
    print(f"\n=== 昼夜负值比例差异分析 ===")
    if total_daytime > 0 and total_nighttime > 0:
        try:
            # 构建列联表
            contingency_table = [
                [negative_daytime, total_daytime - negative_daytime],  # 白天: [负值数, 非负值数]
                [negative_nighttime, total_nighttime - negative_nighttime]  # 夜晚: [负值数, 非负值数]
            ]
            
            # 卡方检验
            chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
            
            print(f"卡方检验结果:")
            print(f"卡方值: {chi2:.4f}")
            print(f"P值: {p_value:.4f}")
            print(f"自由度: {dof}")
            
            if p_value < 0.05:
                print("结论: 昼夜负值比例存在显著差异 (p < 0.05)")
                if negative_ratio_day > negative_ratio_night:
                    print("白天负值比例显著高于夜晚")
                else:
                    print("夜晚负值比例显著高于白天")
            else:
                print("结论: 昼夜负值比例无显著差异 (p >= 0.05)")
            
            # 计算相对风险
            if negative_ratio_night > 0:
                rr = negative_ratio_day / negative_ratio_night
                print(f"相对风险 (白天/夜晚): {rr:.4f}")
            else:
                print("相对风险: 夜晚无负值，无法计算")
                
        except Exception as e:
            print(f"统计检验出错: {e}")
    
except Exception as e:
    print(f"处理文件时出错: {e}")
    import traceback
    traceback.print_exc()