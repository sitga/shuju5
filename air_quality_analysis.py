# -*- coding: utf-8 -*-
"""
空气质量监测数据分析系统
模拟某城市近1年的空气质量监测数据，分析空气质量等级分布、污染物浓度趋势、季节变化、首要污染物
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random
import os

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


# ==================== AQI计算标准（GB3095-2012简化版） ====================

# 污染物浓度限值（单位：μg/m³，CO为mg/m³）
# 格式：[(下限, 上限, IAQI下限, IAQI上限), ...]
IAQI_BREAKPOINTS = {
    'PM2.5': [(0, 35, 0, 50), (35, 75, 50, 100), (75, 115, 100, 150), 
              (115, 150, 150, 200), (150, 250, 200, 300), (250, 350, 300, 400), (350, 500, 400, 500)],
    'PM10': [(0, 50, 0, 50), (50, 150, 50, 100), (150, 250, 100, 150),
             (250, 350, 150, 200), (350, 420, 200, 300), (420, 500, 300, 400), (500, 600, 400, 500)],
    'O3': [(0, 100, 0, 50), (100, 160, 50, 100), (160, 215, 100, 150),
           (215, 265, 150, 200), (265, 800, 200, 300)],
    'NO2': [(0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 150),
            (180, 280, 150, 200), (280, 565, 200, 300), (565, 750, 300, 400), (750, 940, 400, 500)],
    'SO2': [(0, 50, 0, 50), (50, 150, 50, 100), (150, 475, 100, 150),
            (475, 800, 150, 200), (800, 1600, 200, 300), (1600, 2100, 300, 400), (2100, 2620, 400, 500)],
    'CO': [(0, 2, 0, 50), (2, 4, 50, 100), (4, 14, 100, 150),
           (14, 24, 150, 200), (24, 36, 200, 300), (36, 48, 300, 400), (48, 60, 400, 500)]  # CO单位为mg/m³
}

# 空气质量等级
AQI_LEVELS = {
    (0, 50): '优',
    (51, 100): '良',
    (101, 150): '轻度污染',
    (151, 200): '中度污染',
    (201, 300): '重度污染',
    (301, 500): '严重污染'
}


def calculate_iaqi(pollutant, concentration):
    """
    计算单项污染物的IAQI
    :param pollutant: 污染物名称
    :param concentration: 浓度值
    :return: IAQI值
    """
    if pd.isna(concentration):
        return np.nan
    
    breakpoints = IAQI_BREAKPOINTS.get(pollutant, [])
    
    for bp in breakpoints:
        c_low, c_high, i_low, i_high = bp
        if c_low <= concentration <= c_high:
            iaqi = ((i_high - i_low) / (c_high - c_low)) * (concentration - c_low) + i_low
            return round(iaqi)
    
    # 超出范围的处理
    if concentration > breakpoints[-1][1]:
        return 500
    return 0


def calculate_aqi(row):
    """
    计算AQI和首要污染物
    :param row: 包含各污染物浓度的DataFrame行
    :return: (AQI, 首要污染物)
    """
    pollutants = ['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']
    iaqi_dict = {}
    
    for p in pollutants:
        iaqi = calculate_iaqi(p, row.get(p, np.nan))
        iaqi_dict[p] = iaqi
    
    # 过滤掉NaN值
    valid_iaqi = {k: v for k, v in iaqi_dict.items() if not pd.isna(v)}
    
    if not valid_iaqi:
        return np.nan, None
    
    aqi = max(valid_iaqi.values())
    primary_pollutant = max(valid_iaqi, key=valid_iaqi.get)
    
    return aqi, primary_pollutant


def get_aqi_level(aqi):
    """
    根据AQI获取空气质量等级
    :param aqi: AQI值
    :return: 空气质量等级
    """
    if pd.isna(aqi):
        return None
    for (low, high), level in AQI_LEVELS.items():
        if low <= aqi <= high:
            return level
    return '严重污染' if aqi > 500 else None


# ==================== 数据生成模块 ====================

def generate_air_quality_data(n_records=100000, n_stations=15, start_date=None, end_date=None):
    """
    生成模拟空气质量监测数据
    :param n_records: 记录数
    :param n_stations: 监测站点数
    :param start_date: 开始日期
    :param end_date: 结束日期
    :return: DataFrame
    """
    if start_date is None:
        start_date = datetime.now() - timedelta(days=365)
    if end_date is None:
        end_date = datetime.now()
    
    # 生成站点ID
    station_ids = [f'ST{str(i).zfill(3)}' for i in range(1, n_stations + 1)]
    
    # 生成日期范围
    date_range = pd.date_range(start=start_date, end=end_date, freq='h')
    
    data = []
    
    # 为每个站点每小时生成数据
    for station_id in station_ids:
        # 站点基础特征（某些站点可能污染更严重）
        station_factor = random.uniform(0.8, 1.5)
        
        for date in date_range:
            # 季节性因子（冬季污染更重）
            month = date.month
            if month in [12, 1, 2]:  # 冬季
                season_factor = 1.5
            elif month in [3, 4, 5]:  # 春季
                season_factor = 1.1
            elif month in [6, 7, 8]:  # 夏季
                season_factor = 0.8
            else:  # 秋季
                season_factor = 1.0
            
            # 时段因子（早晚高峰污染更重）
            hour = date.hour
            if hour in [7, 8, 9, 17, 18, 19]:  # 早晚高峰
                hour_factor = 1.3
            elif hour in [0, 1, 2, 3, 4, 5]:  # 深夜
                hour_factor = 0.7
            else:
                hour_factor = 1.0
            
            # 基础浓度值
            base_pm25 = 35 * station_factor * season_factor * hour_factor
            base_pm10 = 50 * station_factor * season_factor * hour_factor
            base_o3 = 80 * (1.5 - season_factor * 0.5)  # 夏季O3更高
            base_no2 = 30 * station_factor * hour_factor
            base_so2 = 15 * station_factor
            base_co = 0.8 * station_factor * hour_factor
            
            # 添加随机波动
            record = {
                'station_id': station_id,
                'date': date,
                'PM2.5': max(0, np.random.normal(base_pm25, base_pm25 * 0.3)),
                'PM10': max(0, np.random.normal(base_pm10, base_pm10 * 0.3)),
                'O3': max(0, np.random.normal(base_o3, base_o3 * 0.25)),
                'NO2': max(0, np.random.normal(base_no2, base_no2 * 0.3)),
                'SO2': max(0, np.random.normal(base_so2, base_so2 * 0.3)),
                'CO': max(0, np.random.normal(base_co, base_co * 0.25))
            }
            
            data.append(record)
    
    df = pd.DataFrame(data)
    
    # 限制记录数
    if len(df) > n_records:
        df = df.sample(n=n_records, random_state=42).reset_index(drop=True)
    
    # 计算AQI和等级
    print("正在计算AQI...")
    aqi_results = df.apply(lambda row: calculate_aqi(row), axis=1)
    df['AQI'] = [r[0] for r in aqi_results]
    df['primary_pollutant'] = [r[1] for r in aqi_results]
    df['air_quality_level'] = df['AQI'].apply(get_aqi_level)
    
    return df


# ==================== 数据清洗模块 ====================

def clean_data(df):
    """
    清洗数据：处理缺失值、异常值、重复记录
    :param df: 原始DataFrame
    :return: 清洗后的DataFrame
    """
    print(f"原始数据量: {len(df)}")
    
    # 1. 删除完全重复的记录
    df_cleaned = df.drop_duplicates()
    print(f"删除重复记录后: {len(df_cleaned)}")
    
    # 2. 处理缺失值
    # 对于污染物浓度，使用同站点同小时的均值填充
    pollutants = ['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']
    
    for col in pollutants:
        if df_cleaned[col].isna().sum() > 0:
            # 按站点和小时分组填充
            df_cleaned[col] = df_cleaned.groupby(['station_id', df_cleaned['date'].dt.hour])[col].transform(
                lambda x: x.fillna(x.mean())
            )
            # 剩余缺失值用全局均值填充
            df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mean())
    
    # 3. 处理异常值
    # AQI范围检查
    df_cleaned = df_cleaned[(df_cleaned['AQI'] >= 0) & (df_cleaned['AQI'] <= 500)]
    
    # 污染物浓度合理范围检查
    valid_ranges = {
        'PM2.5': (0, 500),
        'PM10': (0, 600),
        'O3': (0, 800),
        'NO2': (0, 1000),
        'SO2': (0, 3000),
        'CO': (0, 100)
    }
    
    for col, (min_val, max_val) in valid_ranges.items():
        # 标记异常值
        outliers = (df_cleaned[col] < min_val) | (df_cleaned[col] > max_val)
        if outliers.sum() > 0:
            print(f"{col} 发现 {outliers.sum()} 个异常值")
            # 用边界值替换
            df_cleaned.loc[df_cleaned[col] < min_val, col] = min_val
            df_cleaned.loc[df_cleaned[col] > max_val, col] = max_val
    
    # 重新计算AQI（因为可能修改了浓度值）
    print("重新计算AQI...")
    aqi_results = df_cleaned.apply(lambda row: calculate_aqi(row), axis=1)
    df_cleaned['AQI'] = [r[0] for r in aqi_results]
    df_cleaned['primary_pollutant'] = [r[1] for r in aqi_results]
    df_cleaned['air_quality_level'] = df_cleaned['AQI'].apply(get_aqi_level)
    
    print(f"清洗后数据量: {len(df_cleaned)}")
    return df_cleaned


# ==================== 统计分析模块 ====================

def analyze_air_quality(df):
    """
    空气质量统计分析
    :param df: 清洗后的DataFrame
    :return: 统计结果字典
    """
    results = {}
    
    # 1. 空气质量等级分布（按年）
    level_distribution = df['air_quality_level'].value_counts()
    results['level_distribution'] = level_distribution
    print("\n=== 空气质量等级分布（全年） ===")
    print(level_distribution)
    
    # 2. 空气质量等级分布（按季）
    df['season'] = df['date'].dt.month.map({12: '冬季', 1: '冬季', 2: '冬季',
                                             3: '春季', 4: '春季', 5: '春季',
                                             6: '夏季', 7: '夏季', 8: '夏季',
                                             9: '秋季', 10: '秋季', 11: '秋季'})
    level_by_season = pd.crosstab(df['season'], df['air_quality_level'])
    results['level_by_season'] = level_by_season
    print("\n=== 空气质量等级分布（按季） ===")
    print(level_by_season)
    
    # 3. 不同污染物的月度浓度趋势
    df['year_month'] = df['date'].dt.to_period('M')
    pollutants = ['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']
    monthly_trend = df.groupby('year_month')[pollutants].mean()
    results['monthly_trend'] = monthly_trend
    print("\n=== 月度污染物平均浓度 ===")
    print(monthly_trend)
    
    # 4. 首要污染物分布
    primary_pollutant_dist = df['primary_pollutant'].value_counts()
    results['primary_pollutant_dist'] = primary_pollutant_dist
    print("\n=== 首要污染物分布 ===")
    print(primary_pollutant_dist)
    
    # 5. 不同监测站点的平均AQI对比
    station_aqi = df.groupby('station_id')['AQI'].mean().sort_values()
    results['station_aqi'] = station_aqi
    print("\n=== 监测站点平均AQI排名（从低到高） ===")
    print(station_aqi)
    
    return results


# ==================== 可视化模块 ====================

def create_visualizations(df, results, output_dir='output'):
    """
    创建可视化图表
    :param df: 清洗后的DataFrame
    :param results: 统计分析结果
    :param output_dir: 输出目录
    """
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 定义颜色方案
    colors = {
        '优': '#00E400',
        '良': '#FFFF00',
        '轻度污染': '#FF7E00',
        '中度污染': '#FF0000',
        '重度污染': '#99004C',
        '严重污染': '#7E0023'
    }
    
    pollutant_colors = {
        'PM2.5': '#FF6B6B',
        'PM10': '#4ECDC4',
        'O3': '#45B7D1',
        'NO2': '#96CEB4',
        'SO2': '#FFEAA7',
        'CO': '#DDA0DD'
    }
    
    # 1. 折线图：近12个月不同污染物的平均浓度趋势
    fig, ax = plt.subplots(figsize=(12, 6))
    monthly_trend = results['monthly_trend']
    
    for pollutant in monthly_trend.columns:
        ax.plot(monthly_trend.index.astype(str), monthly_trend[pollutant], 
                marker='o', linewidth=2, label=pollutant, color=pollutant_colors.get(pollutant))
    
    ax.set_xlabel('月份', fontsize=12)
    ax.set_ylabel('浓度 (μg/m³, CO为mg/m³)', fontsize=12)
    ax.set_title('近12个月不同污染物平均浓度趋势', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/monthly_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {output_dir}/monthly_trend.png")
    
    # 2. 堆叠柱状图：按季的空气质量等级分布
    fig, ax = plt.subplots(figsize=(10, 6))
    level_by_season = results['level_by_season']
    
    # 确保顺序一致
    season_order = ['春季', '夏季', '秋季', '冬季']
    level_order = ['优', '良', '轻度污染', '中度污染', '重度污染', '严重污染']
    
    level_by_season = level_by_season.reindex(season_order)
    level_by_season = level_by_season.reindex(columns=level_order, fill_value=0)
    
    bottom = np.zeros(len(season_order))
    for level in level_order:
        if level in level_by_season.columns:
            values = level_by_season[level].values
            ax.bar(season_order, values, bottom=bottom, label=level, 
                   color=colors.get(level, '#808080'))
            bottom += values
    
    ax.set_xlabel('季节', fontsize=12)
    ax.set_ylabel('天数', fontsize=12)
    ax.set_title('按季的空气质量等级分布', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/seasonal_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {output_dir}/seasonal_distribution.png")
    
    # 3. 饼图：首要污染物分布
    fig, ax = plt.subplots(figsize=(10, 8))
    primary_pollutant_dist = results['primary_pollutant_dist']
    
    wedges, texts, autotexts = ax.pie(primary_pollutant_dist.values, 
                                       labels=primary_pollutant_dist.index,
                                       autopct='%1.1f%%',
                                       colors=[pollutant_colors.get(p, '#808080') for p in primary_pollutant_dist.index],
                                       startangle=90,
                                       textprops={'fontsize': 11})
    
    ax.set_title('首要污染物分布', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/primary_pollutant_pie.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {output_dir}/primary_pollutant_pie.png")
    
    # 4. 水平柱状图：不同监测站点的平均AQI排名（从低到高）
    fig, ax = plt.subplots(figsize=(12, 8))
    station_aqi = results['station_aqi'].sort_values(ascending=True)
    
    # 根据AQI值设置颜色
    bar_colors = []
    for aqi in station_aqi.values:
        if aqi <= 50:
            bar_colors.append(colors['优'])
        elif aqi <= 100:
            bar_colors.append(colors['良'])
        elif aqi <= 150:
            bar_colors.append(colors['轻度污染'])
        elif aqi <= 200:
            bar_colors.append(colors['中度污染'])
        elif aqi <= 300:
            bar_colors.append(colors['重度污染'])
        else:
            bar_colors.append(colors['严重污染'])
    
    bars = ax.barh(range(len(station_aqi)), station_aqi.values, color=bar_colors)
    ax.set_yticks(range(len(station_aqi)))
    ax.set_yticklabels(station_aqi.index)
    ax.set_xlabel('平均AQI', fontsize=12)
    ax.set_ylabel('监测站点', fontsize=12)
    ax.set_title('不同监测站点的平均AQI排名（从低到高）', fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    
    # 添加数值标签
    for i, (idx, val) in enumerate(station_aqi.items()):
        ax.text(val + 2, i, f'{val:.1f}', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/station_aqi_ranking.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {output_dir}/station_aqi_ranking.png")


# ==================== 主程序 ====================

def main():
    """
    主程序入口
    """
    print("=" * 60)
    print("空气质量监测数据分析系统")
    print("=" * 60)
    
    # 1. 生成数据
    print("\n【步骤1】生成模拟监测数据...")
    df = generate_air_quality_data(n_records=100000, n_stations=15)
    print(f"数据生成完成，共 {len(df)} 条记录")
    
    # 保存原始数据
    df.to_csv('raw_air_quality_data.csv', index=False, encoding='utf-8-sig')
    print("原始数据已保存至: raw_air_quality_data.csv")
    
    # 2. 数据清洗
    print("\n【步骤2】数据清洗...")
    df_cleaned = clean_data(df)
    
    # 保存清洗后的数据
    df_cleaned.to_csv('cleaned_air_quality_data.csv', index=False, encoding='utf-8-sig')
    print("清洗后数据已保存至: cleaned_air_quality_data.csv")
    
    # 3. 统计分析
    print("\n【步骤3】统计分析...")
    results = analyze_air_quality(df_cleaned)
    
    # 4. 可视化
    print("\n【步骤4】生成可视化图表...")
    create_visualizations(df_cleaned, results)
    
    print("\n" + "=" * 60)
    print("分析完成！所有结果已保存至 output 目录")
    print("=" * 60)


if __name__ == '__main__':
    main()
