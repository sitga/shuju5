import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
from datetime import datetime, timedelta

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def calculate_aqi_and_level(row):
    pollutants = [
        ('PM2.5', row['PM2.5'], [0, 35, 75, 115, 150, 250, 350, 500]),
        ('PM10', row['PM10'], [0, 50, 150, 250, 350, 420, 500, 600]),
        ('O3', row['O3'], [0, 160, 200, 300, 400, 800, 1000, 1200]),
        ('NO2', row['NO2'], [0, 40, 80, 180, 280, 565, 750, 940]),
        ('SO2', row['SO2'], [0, 50, 150, 475, 800, 1600, 2100, 2620]),
        ('CO', row['CO'], [0, 2, 4, 14, 24, 36, 48, 60])
    ]
    aqi_levels = [0, 50, 100, 150, 200, 300, 400, 500]
    level_names = ['优', '良', '轻度污染', '中度污染', '重度污染', '严重污染']
    
    max_aqi = 0
    primary_pollutant = ''
    
    for pollutant_name, concentration, breaks in pollutants:
        iaqi = 0
        for i in range(len(breaks) - 1):
            if breaks[i] <= concentration <= breaks[i + 1]:
                iaqi = aqi_levels[i] + (concentration - breaks[i]) * (aqi_levels[i + 1] - aqi_levels[i]) / (breaks[i + 1] - breaks[i])
                break
        if iaqi > max_aqi:
            max_aqi = iaqi
            primary_pollutant = pollutant_name
    
    level_idx = 0
    for i in range(len(aqi_levels) - 1):
        if aqi_levels[i] < max_aqi <= aqi_levels[i + 1]:
            level_idx = i
            break
    
    return pd.Series([int(round(max_aqi)), level_names[min(level_idx, len(level_names) - 1)], primary_pollutant])


def generate_air_quality_data(n_stations=20, n_records=100000):
    np.random.seed(42)
    random.seed(42)
    
    station_ids = [f'ST{i:03d}' for i in range(1, n_stations + 1)]
    
    start_date = datetime.now() - timedelta(days=365)
    dates = [start_date + timedelta(days=random.randint(0, 364)) for _ in range(n_records)]
    
    seasonal_factor = []
    for d in dates:
        month = d.month
        if month in [12, 1, 2]:
            seasonal_factor.append(1.5)
        elif month in [3, 4, 5]:
            seasonal_factor.append(1.2)
        elif month in [6, 7, 8]:
            seasonal_factor.append(0.7)
        else:
            seasonal_factor.append(1.0)
    
    seasonal_factor = np.array(seasonal_factor)
    
    data = {
        '监测站点ID': np.random.choice(station_ids, n_records),
        '监测日期': dates,
        'PM2.5': np.random.normal(35, 20, n_records) * seasonal_factor,
        'PM10': np.random.normal(70, 35, n_records) * seasonal_factor,
        'O3': np.random.normal(80, 40, n_records) * (2 - seasonal_factor),
        'NO2': np.random.normal(30, 15, n_records) * seasonal_factor,
        'SO2': np.random.normal(20, 10, n_records) * seasonal_factor,
        'CO': np.random.normal(1.0, 0.5, n_records) * seasonal_factor
    }
    
    df = pd.DataFrame(data)
    
    for col in ['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']:
        df[col] = df[col].clip(lower=0)
    
    df[['AQI', '空气质量等级', '首要污染物']] = df.apply(calculate_aqi_and_level, axis=1)
    
    return df


def clean_air_quality_data(df):
    print("=" * 50)
    print("数据清洗前统计：")
    print(f"总记录数: {len(df)}")
    print(f"缺失值数量:\n{df.isnull().sum()}")
    
    df = df.drop_duplicates()
    print(f"\n删除重复记录后: {len(df)} 条")
    
    df = df[(df['AQI'] >= 0) & (df['AQI'] <= 500)]
    print(f"删除AQI异常值(0-500)后: {len(df)} 条")
    
    df = df[(df['PM2.5'] >= 0) & (df['PM2.5'] <= 500)]
    df = df[(df['PM10'] >= 0) & (df['PM10'] <= 600)]
    df = df[(df['O3'] >= 0) & (df['O3'] <= 1200)]
    df = df[(df['NO2'] >= 0) & (df['NO2'] <= 940)]
    df = df[(df['SO2'] >= 0) & (df['SO2'] <= 2620)]
    df = df[(df['CO'] >= 0) & (df['CO'] <= 60)]
    print(f"删除污染物浓度异常值后: {len(df)} 条")
    
    df = df.dropna()
    print(f"删除缺失值后: {len(df)} 条")
    print("=" * 50)
    
    return df


def analyze_data(df):
    df['月份'] = df['监测日期'].dt.to_period('M')
    df['季节'] = df['监测日期'].dt.month.map({1: '冬季', 2: '冬季', 3: '春季', 4: '春季', 5: '春季',
                                             6: '夏季', 7: '夏季', 8: '夏季', 9: '秋季', 10: '秋季', 11: '秋季', 12: '冬季'})
    
    level_order = ['优', '良', '轻度污染', '中度污染', '重度污染', '严重污染']
    
    annual_level_dist = df['空气质量等级'].value_counts().reindex(level_order)
    print("\n空气质量等级分布（全年）：")
    print(annual_level_dist)
    
    seasonal_level_dist = pd.crosstab(df['季节'], df['空气质量等级'])
    print("\n空气质量等级分布（按季）：")
    print(seasonal_level_dist)
    
    monthly_trend = df.groupby('月份')[['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']].mean()
    print("\n不同污染物月度平均浓度：")
    print(monthly_trend)
    
    primary_pollutant_dist = df['首要污染物'].value_counts()
    print("\n首要污染物分布：")
    print(primary_pollutant_dist)
    
    station_aqi = df.groupby('监测站点ID')['AQI'].mean().sort_values()
    print("\n各监测站点平均AQI：")
    print(station_aqi)
    
    return {
        'annual_level_dist': annual_level_dist,
        'seasonal_level_dist': seasonal_level_dist,
        'monthly_trend': monthly_trend,
        'primary_pollutant_dist': primary_pollutant_dist,
        'station_aqi': station_aqi
    }


def plot_monthly_trend(monthly_trend, save_path='monthly_pollutant_trend.png'):
    plt.figure(figsize=(12, 6))
    
    pollutants = ['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
    
    for i, pollutant in enumerate(pollutants):
        if pollutant == 'CO':
            ax2 = plt.twinx()
            ax2.plot(monthly_trend.index.astype(str), monthly_trend[pollutant], 
                     marker='o', label=pollutant, color=colors[i], linewidth=2)
            ax2.set_ylabel('CO浓度 (mg/立方米)')
        else:
            plt.plot(monthly_trend.index.astype(str), monthly_trend[pollutant], 
                     marker='o', label=pollutant, color=colors[i], linewidth=2)
    
    plt.title('近12个月不同污染物平均浓度趋势')
    plt.xlabel('月份')
    plt.ylabel('浓度 (μg/立方米)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")


def plot_seasonal_level_dist(seasonal_level_dist, save_path='seasonal_quality_dist.png'):
    level_order = ['优', '良', '轻度污染', '中度污染', '重度污染', '严重污染']
    colors = ['#27AE60', '#F1C40F', '#F39C12', '#E67E22', '#E74C3C', '#C0392B']
    
    seasonal_order = ['春季', '夏季', '秋季', '冬季']
    available_levels = [level for level in level_order if level in seasonal_level_dist.columns]
    seasonal_data = seasonal_level_dist.reindex(seasonal_order)[available_levels]
    
    ax = seasonal_data.plot(kind='bar', stacked=True, figsize=(10, 6), color=colors[:len(available_levels)])
    
    plt.title('按季的空气质量等级分布')
    plt.xlabel('季节')
    plt.ylabel('记录数')
    plt.legend(title='空气质量等级', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")


def plot_primary_pollutant_pie(primary_pollutant_dist, save_path='primary_pollutant_pie.png'):
    plt.figure(figsize=(8, 8))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
    
    wedges, texts, autotexts = plt.pie(primary_pollutant_dist.values, 
                                        labels=primary_pollutant_dist.index,
                                        autopct='%1.1f%%',
                                        colors=colors[:len(primary_pollutant_dist)],
                                        startangle=90)
    
    plt.title('首要污染物分布')
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")


def plot_station_aqi_rank(station_aqi, save_path='station_aqi_rank.png'):
    plt.figure(figsize=(10, 8))
    
    colors = ['#27AE60' if x < 100 else '#F39C12' if x < 150 else '#E74C3C' for x in station_aqi.values]
    
    plt.barh(station_aqi.index, station_aqi.values, color=colors)
    
    plt.title('不同监测站点的平均AQI排名（从低到高）')
    plt.xlabel('平均AQI')
    plt.ylabel('监测站点ID')
    
    for i, v in enumerate(station_aqi.values):
        plt.text(v + 1, i, f'{v:.1f}', va='center')
    
    plt.axvline(x=100, color='red', linestyle='--', alpha=0.7, label='良/轻度污染分界线')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")


def main():
    print("开始生成空气质量监测数据...")
    df = generate_air_quality_data(n_stations=20, n_records=100000)
    print(f"生成数据完成，共 {len(df)} 条记录")
    
    print("\n开始数据清洗...")
    df_clean = clean_air_quality_data(df)
    
    print("\n开始统计分析...")
    results = analyze_data(df_clean)
    
    print("\n开始生成可视化图表...")
    plot_monthly_trend(results['monthly_trend'])
    plot_seasonal_level_dist(results['seasonal_level_dist'])
    plot_primary_pollutant_pie(results['primary_pollutant_dist'])
    plot_station_aqi_rank(results['station_aqi'])
    
    df_clean.to_csv('air_quality_cleaned.csv', index=False, encoding='utf-8-sig')
    print("\n已保存清洗后的数据到 air_quality_cleaned.csv")
    print("\n空气质量数据分析完成！")


if __name__ == "__main__":
    main()
