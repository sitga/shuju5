# -*- coding: utf-8 -*-
"""
空气质量监测数据分析系统
功能：模拟城市近1年空气质量监测数据，进行数据清洗、统计分析和可视化
作者：空气质量分析团队
日期：2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class AirQualityDataGenerator:
    """空气质量数据生成器"""
    
    def __init__(self, num_records=100000, num_stations=10, start_date='2023-04-01'):
        self.num_records = num_records
        self.num_stations = num_stations
        self.start_date = datetime.strptime(start_date, '%Y-%m-%d')
        self.station_ids = [f'ST{str(i).zfill(3)}' for i in range(1, num_stations + 1)]
        
    def generate_seasonal_factor(self, date):
        month = date.month
        if month in [3, 4, 5]:
            return 1.0, '春季'
        elif month in [6, 7, 8]:
            return 0.7, '夏季'
        elif month in [9, 10, 11]:
            return 0.9, '秋季'
        else:
            return 1.3, '冬季'
    
    def generate_pollutant_concentration(self, date, station_id):
        seasonal_factor, season = self.generate_seasonal_factor(date)
        
        station_factor = 0.8 + (hash(station_id) % 40) / 100.0
        
        random_factor = np.random.uniform(0.8, 1.2)
        
        pm25_base = 35 * seasonal_factor * station_factor * random_factor
        pm25 = max(5, min(500, np.random.normal(pm25_base, pm25_base * 0.3)))
        
        pm10_base = pm25 * np.random.uniform(1.5, 2.5)
        pm10 = max(10, min(600, pm10_base))
        
        o3_base = 80 if season == '夏季' else 50
        o3 = max(10, min(300, np.random.normal(o3_base * random_factor, 30)))
        
        no2_base = 30 * seasonal_factor
        no2 = max(5, min(250, np.random.normal(no2_base, 15)))
        
        so2_base = 15 * seasonal_factor
        so2 = max(3, min(200, np.random.normal(so2_base, 10)))
        
        co_base = 0.8 * seasonal_factor
        co = max(0.1, min(10, np.random.normal(co_base, 0.3)))
        
        return {
            'PM2.5': round(pm25, 1),
            'PM10': round(pm10, 1),
            'O3': round(o3, 1),
            'NO2': round(no2, 1),
            'SO2': round(so2, 1),
            'CO': round(co, 2)
        }
    
    def generate_data(self):
        """生成完整的监测数据"""
        print("正在生成10万条空气质量监测数据...")
        
        data = []
        days = 365
        records_per_day = self.num_records // days
        
        for day_offset in range(days):
            current_date = self.start_date + timedelta(days=day_offset)
            
            for _ in range(records_per_day):
                station_id = random.choice(self.station_ids)
                pollutants = self.generate_pollutant_concentration(current_date, station_id)
                hour = random.randint(0, 23)
                minute = random.randint(0, 59)
                time_str = f"{hour:02d}:{minute:02d}"
                
                record = {
                    '监测站点ID': station_id,
                    '监测日期': current_date.strftime('%Y-%m-%d'),
                    '监测时间': time_str,
                    'PM2.5': pollutants['PM2.5'],
                    'PM10': pollutants['PM10'],
                    'O3': pollutants['O3'],
                    'NO2': pollutants['NO2'],
                    'SO2': pollutants['SO2'],
                    'CO': pollutants['CO']
                }
                data.append(record)
        
        remaining = self.num_records - len(data)
        for _ in range(remaining):
            current_date = self.start_date + timedelta(days=random.randint(0, days-1))
            station_id = random.choice(self.station_ids)
            pollutants = self.generate_pollutant_concentration(current_date, station_id)
            hour = random.randint(0, 23)
            minute = random.randint(0, 59)
            time_str = f"{hour:02d}:{minute:02d}"
            
            record = {
                '监测站点ID': station_id,
                '监测日期': current_date.strftime('%Y-%m-%d'),
                '监测时间': time_str,
                'PM2.5': pollutants['PM2.5'],
                'PM10': pollutants['PM10'],
                'O3': pollutants['O3'],
                'NO2': pollutants['NO2'],
                'SO2': pollutants['SO2'],
                'CO': pollutants['CO']
            }
            data.append(record)
        
        df = pd.DataFrame(data)
        print(f"数据生成完成，共{len(df)}条记录")
        return df


class AQICalculator:
    """AQI计算器 - 基于GB3095-2012标准简化版"""
    
    IAQI_BREAKPOINTS = {
        'PM2.5': [(0, 35, 0, 50), (35, 75, 50, 100), (75, 115, 100, 150),
                  (115, 150, 150, 200), (150, 250, 200, 300), (250, 350, 300, 400),
                  (350, 500, 400, 500)],
        'PM10': [(0, 50, 0, 50), (50, 150, 50, 100), (150, 250, 100, 150),
                 (250, 350, 150, 200), (350, 420, 200, 300), (420, 500, 300, 400),
                 (500, 600, 400, 500)],
        'O3': [(0, 100, 0, 50), (100, 160, 50, 100), (160, 215, 100, 150),
               (215, 265, 150, 200), (265, 800, 200, 300)],
        'NO2': [(0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 150),
                (180, 280, 150, 200), (280, 565, 200, 300), (565, 750, 300, 400),
                (750, 940, 400, 500)],
        'SO2': [(0, 50, 0, 50), (50, 150, 50, 100), (150, 475, 100, 150),
                (475, 800, 150, 200), (800, 1600, 200, 300), (1600, 2100, 300, 400),
                (2100, 2620, 400, 500)],
        'CO': [(0, 2, 0, 50), (2, 4, 50, 100), (4, 14, 100, 150),
               (14, 24, 150, 200), (24, 36, 200, 300), (36, 48, 300, 400),
               (48, 60, 400, 500)]
    }
    
    QUALITY_LEVELS = [
        (0, 50, '优', '#00e400'),
        (51, 100, '良', '#ffff00'),
        (101, 150, '轻度污染', '#ff7e00'),
        (151, 200, '中度污染', '#ff0000'),
        (201, 300, '重度污染', '#99004c'),
        (301, 500, '严重污染', '#7e0023')
    ]
    
    @classmethod
    def calculate_iaqi(cls, pollutant, concentration):
        """计算单项污染物的IAQI"""
        if pollutant not in cls.IAQI_BREAKPOINTS:
            return 0
        
        breakpoints = cls.IAQI_BREAKPOINTS[pollutant]
        
        for bp in breakpoints:
            c_low, c_high, i_low, i_high = bp
            if c_low <= concentration <= c_high:
                iaqi = ((i_high - i_low) / (c_high - c_low)) * (concentration - c_low) + i_low
                return round(iaqi)
        
        if concentration > breakpoints[-1][1]:
            return 500
        return 0
    
    @classmethod
    def calculate_aqi(cls, row):
        """计算AQI（取各污染物IAQI最大值）"""
        pollutants = ['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']
        iaqi_values = {}
        
        for p in pollutants:
            if pd.notna(row[p]):
                iaqi_values[p] = cls.calculate_iaqi(p, row[p])
        
        if not iaqi_values:
            return 0, '未知', '未知'
        
        aqi = max(iaqi_values.values())
        primary_pollutant = max(iaqi_values, key=iaqi_values.get)
        
        quality_level = '严重污染'
        for level in cls.QUALITY_LEVELS:
            if level[0] <= aqi <= level[1]:
                quality_level = level[2]
                break
        
        return aqi, quality_level, primary_pollutant
    
    @classmethod
    def add_aqi_to_dataframe(cls, df):
        """为DataFrame添加AQI、空气质量等级和首要污染物列"""
        print("正在计算AQI和空气质量等级...")
        
        aqi_values = []
        quality_levels = []
        primary_pollutants = []
        
        for idx, row in df.iterrows():
            aqi, level, primary = cls.calculate_aqi(row)
            aqi_values.append(aqi)
            quality_levels.append(level)
            primary_pollutants.append(primary)
            
            if idx % 10000 == 0:
                print(f"已处理 {idx}/{len(df)} 条记录")
        
        df['AQI'] = aqi_values
        df['空气质量等级'] = quality_levels
        df['首要污染物'] = primary_pollutants
        
        print("AQI计算完成")
        return df


class DataCleaner:
    """数据清洗器"""
    
    @staticmethod
    def clean_data(df):
        """执行完整的数据清洗流程"""
        print("\n========== 开始数据清洗 ==========")
        original_count = len(df)
        print(f"原始数据量：{original_count} 条")
        
        df = DataCleaner.handle_missing_values(df)
        df = DataCleaner.handle_outliers(df)
        df = DataCleaner.handle_duplicates(df)
        
        final_count = len(df)
        print(f"清洗后数据量：{final_count} 条")
        print(f"共删除 {original_count - final_count} 条记录")
        print("========== 数据清洗完成 ==========\n")
        
        return df
    
    @staticmethod
    def handle_missing_values(df):
        """处理缺失值"""
        print("\n--- 处理缺失值 ---")
        missing_count = df.isnull().sum().sum()
        print(f"发现缺失值：{missing_count} 个")
        
        pollutants = ['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']
        for p in pollutants:
            if p in df.columns:
                missing = df[p].isnull().sum()
                if missing > 0:
                    median_val = df[p].median()
                    df[p].fillna(median_val, inplace=True)
                    print(f"  {p}：填充 {missing} 个缺失值为中位数 {median_val:.2f}")
        
        return df
    
    @staticmethod
    def handle_outliers(df):
        """处理异常值"""
        print("\n--- 处理异常值 ---")
        
        aqi_outliers = df[(df['AQI'] < 0) | (df['AQI'] > 500)].index
        print(f"AOI异常值（<0 或 >500）：{len(aqi_outliers)} 条")
        df = df.drop(aqi_outliers)
        
        pollutant_ranges = {
            'PM2.5': (0, 500),
            'PM10': (0, 600),
            'O3': (0, 300),
            'NO2': (0, 250),
            'SO2': (0, 200),
            'CO': (0, 10)
        }
        
        for pollutant, (min_val, max_val) in pollutant_ranges.items():
            if pollutant in df.columns:
                outliers = df[(df[pollutant] < min_val) | (df[pollutant] > max_val)].index
                if len(outliers) > 0:
                    print(f"{pollutant} 异常值（超出范围 {min_val}-{max_val}）：{len(outliers)} 条")
                    df = df.drop(outliers)
        
        return df
    
    @staticmethod
    def handle_duplicates(df):
        """处理重复记录"""
        print("\n--- 处理重复记录 ---")
        duplicates = df.duplicated().sum()
        print(f"发现重复记录：{duplicates} 条")
        
        df = df.drop_duplicates()
        
        if '监测时间' in df.columns:
            station_datetime_duplicates = df.duplicated(subset=['监测站点ID', '监测日期', '监测时间'], keep='first').sum()
            if station_datetime_duplicates > 0:
                print(f"同一站点同一时间的重复记录：{station_datetime_duplicates} 条（保留第一条）")
                df = df.drop_duplicates(subset=['监测站点ID', '监测日期', '监测时间'], keep='first')
        
        return df


class StatisticalAnalyzer:
    """统计分析器"""
    
    def __init__(self, df):
        self.df = df
        self.df['监测日期'] = pd.to_datetime(self.df['监测日期'])
        self.df['月份'] = self.df['监测日期'].dt.month
        self.df['季节'] = self.df['监测日期'].dt.month.apply(self._get_season)
    
    @staticmethod
    def _get_season(month):
        if month in [3, 4, 5]:
            return '春季'
        elif month in [6, 7, 8]:
            return '夏季'
        elif month in [9, 10, 11]:
            return '秋季'
        else:
            return '冬季'
    
    def analyze_quality_distribution(self):
        """分析空气质量等级分布"""
        print("\n========== 空气质量等级分布分析 ==========")
        
        yearly_dist = self.df['空气质量等级'].value_counts()
        print("\n年度空气质量等级分布：")
        print(yearly_dist)
        
        seasonal_dist = self.df.groupby('季节')['空气质量等级'].value_counts().unstack(fill_value=0)
        print("\n按季节空气质量等级分布：")
        print(seasonal_dist)
        
        return yearly_dist, seasonal_dist
    
    def analyze_monthly_trend(self):
        """分析污染物月度浓度趋势"""
        print("\n========== 污染物月度浓度趋势分析 ==========")
        
        pollutants = ['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']
        monthly_avg = self.df.groupby('月份')[pollutants].mean()
        
        print("\n各污染物月度平均浓度：")
        print(monthly_avg.round(2))
        
        return monthly_avg
    
    def analyze_primary_pollutant(self):
        """分析首要污染物分布"""
        print("\n========== 首要污染物分布分析 ==========")
        
        primary_dist = self.df['首要污染物'].value_counts()
        print("\n首要污染物分布：")
        print(primary_dist)
        
        primary_pct = (primary_dist / len(self.df) * 100).round(2)
        print("\n首要污染物占比（%）：")
        print(primary_pct)
        
        return primary_dist
    
    def analyze_station_aqi(self):
        """分析不同监测站点的平均AQI"""
        print("\n========== 监测站点AQI分析 ==========")
        
        station_aqi = self.df.groupby('监测站点ID')['AQI'].agg(['mean', 'max', 'min', 'std']).round(2)
        station_aqi.columns = ['平均AQI', '最大AQI', '最小AQI', '标准差']
        station_aqi = station_aqi.sort_values('平均AQI')
        
        print("\n各监测站点AQI统计（按平均AQI升序排列）：")
        print(station_aqi)
        
        return station_aqi
    
    def run_all_analysis(self):
        """执行所有统计分析"""
        yearly_dist, seasonal_dist = self.analyze_quality_distribution()
        monthly_trend = self.analyze_monthly_trend()
        primary_dist = self.analyze_primary_pollutant()
        station_aqi = self.analyze_station_aqi()
        
        return {
            'yearly_distribution': yearly_dist,
            'seasonal_distribution': seasonal_dist,
            'monthly_trend': monthly_trend,
            'primary_pollutant': primary_dist,
            'station_aqi': station_aqi
        }


class Visualizer:
    """数据可视化器"""
    
    def __init__(self, analysis_results, output_dir='./'):
        self.results = analysis_results
        self.output_dir = output_dir
    
    def plot_monthly_trend(self):
        """绘制近12个月不同污染物的平均浓度趋势折线图"""
        print("\n正在生成：污染物月度浓度趋势折线图...")
        
        monthly_trend = self.results['monthly_trend']
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('近12个月各污染物平均浓度趋势', fontsize=16, fontweight='bold')
        
        pollutants = ['PM2.5', 'PM10', 'O3', 'NO2', 'SO2', 'CO']
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
        units = ['μg/m³', 'μg/m³', 'μg/m³', 'μg/m³', 'μg/m³', 'mg/m³']
        
        for idx, (pollutant, color, unit) in enumerate(zip(pollutants, colors, units)):
            row = idx // 3
            col = idx % 3
            ax = axes[row, col]
            
            months = monthly_trend.index
            values = monthly_trend[pollutant]
            
            ax.plot(months, values, marker='o', linewidth=2, markersize=6, color=color)
            ax.fill_between(months, values, alpha=0.3, color=color)
            
            ax.set_title(f'{pollutant}浓度趋势', fontsize=12, fontweight='bold')
            ax.set_xlabel('月份', fontsize=10)
            ax.set_ylabel(f'浓度 ({unit})', fontsize=10)
            ax.set_xticks(range(1, 13))
            ax.grid(True, alpha=0.3)
            
            for i, (m, v) in enumerate(zip(months, values)):
                ax.annotate(f'{v:.1f}', (m, v), textcoords="offset points", 
                           xytext=(0, 10), ha='center', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}monthly_trend.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("已保存：monthly_trend.png")
    
    def plot_seasonal_distribution(self):
        """绘制按季的空气质量等级分布堆叠柱状图"""
        print("\n正在生成：按季空气质量等级分布堆叠柱状图...")
        
        seasonal_dist = self.results['seasonal_distribution']
        
        seasons_order = ['春季', '夏季', '秋季', '冬季']
        levels_order = ['优', '良', '轻度污染', '中度污染', '重度污染', '严重污染']
        colors = ['#00e400', '#ffff00', '#ff7e00', '#ff0000', '#99004c', '#7e0023']
        
        seasonal_dist = seasonal_dist.reindex(seasons_order)
        
        for level in levels_order:
            if level not in seasonal_dist.columns:
                seasonal_dist[level] = 0
        seasonal_dist = seasonal_dist[levels_order]
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        x = np.arange(len(seasons_order))
        width = 0.6
        
        bottom = np.zeros(len(seasons_order))
        for level, color in zip(levels_order, colors):
            values = seasonal_dist[level].values
            bars = ax.bar(x, values, width, label=level, bottom=bottom, color=color, edgecolor='white')
            
            for i, (v, b) in enumerate(zip(values, bottom)):
                if v > 0:
                    ax.text(i, b + v/2, f'{int(v)}', ha='center', va='center', 
                           fontsize=9, fontweight='bold', color='black')
            
            bottom += values
        
        ax.set_title('按季节空气质量等级分布', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('季节', fontsize=12)
        ax.set_ylabel('记录数', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(seasons_order, fontsize=11)
        ax.legend(title='空气质量等级', loc='upper right', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        
        for i, total in enumerate(bottom):
            ax.text(i, total + 100, f'总计: {int(total)}', ha='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}seasonal_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("已保存：seasonal_distribution.png")
    
    def plot_primary_pollutant_pie(self):
        """绘制首要污染物分布饼图"""
        print("\n正在生成：首要污染物分布饼图...")
        
        primary_dist = self.results['primary_pollutant']
        
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
        explode = [0.05] * len(primary_dist)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        wedges, texts, autotexts = ax.pie(
            primary_dist.values, 
            labels=primary_dist.index,
            autopct='%1.1f%%',
            colors=colors[:len(primary_dist)],
            explode=explode,
            shadow=True,
            startangle=90,
            textprops={'fontsize': 11}
        )
        
        for autotext in autotexts:
            autotext.set_fontsize(10)
            autotext.set_fontweight('bold')
        
        ax.set_title('首要污染物分布', fontsize=16, fontweight='bold', pad=20)
        
        legend_labels = [f'{name}: {count}条 ({count/sum(primary_dist.values)*100:.1f}%)' 
                        for name, count in zip(primary_dist.index, primary_dist.values)]
        ax.legend(wedges, legend_labels, title="污染物详情", loc="center left", 
                 bbox_to_anchor=(1, 0, 0.5, 1), fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}primary_pollutant_pie.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("已保存：primary_pollutant_pie.png")
    
    def plot_station_aqi_ranking(self):
        """绘制不同监测站点的平均AQI排名水平柱状图"""
        print("\n正在生成：监测站点平均AQI排名水平柱状图...")
        
        station_aqi = self.results['station_aqi']
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        stations = station_aqi.index.tolist()
        aqi_values = station_aqi['平均AQI'].values
        
        colors = []
        for aqi in aqi_values:
            if aqi <= 50:
                colors.append('#00e400')
            elif aqi <= 100:
                colors.append('#ffff00')
            elif aqi <= 150:
                colors.append('#ff7e00')
            elif aqi <= 200:
                colors.append('#ff0000')
            elif aqi <= 300:
                colors.append('#99004c')
            else:
                colors.append('#7e0023')
        
        y_pos = np.arange(len(stations))
        bars = ax.barh(y_pos, aqi_values, color=colors, edgecolor='white', height=0.7)
        
        for i, (bar, aqi) in enumerate(zip(bars, aqi_values)):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                   f'{aqi:.1f}', va='center', ha='left', fontsize=10, fontweight='bold')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(stations, fontsize=11)
        ax.set_xlabel('平均AQI', fontsize=12)
        ax.set_title('各监测站点平均AQI排名（从低到高）', fontsize=16, fontweight='bold', pad=20)
        ax.grid(axis='x', alpha=0.3)
        
        ax.axvline(x=50, color='#00e400', linestyle='--', linewidth=1.5, alpha=0.7, label='优良分界(50)')
        ax.axvline(x=100, color='#ffff00', linestyle='--', linewidth=1.5, alpha=0.7, label='良轻度分界(100)')
        ax.axvline(x=150, color='#ff7e00', linestyle='--', linewidth=1.5, alpha=0.7, label='轻中度分界(150)')
        
        ax.legend(loc='lower right', fontsize=9)
        
        ax.set_xlim(0, max(aqi_values) * 1.15)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}station_aqi_ranking.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("已保存：station_aqi_ranking.png")
    
    def generate_all_plots(self):
        """生成所有可视化图表"""
        print("\n========== 开始生成可视化图表 ==========")
        
        self.plot_monthly_trend()
        self.plot_seasonal_distribution()
        self.plot_primary_pollutant_pie()
        self.plot_station_aqi_ranking()
        
        print("\n========== 所有图表生成完成 ==========")


def main():
    """主函数"""
    print("=" * 60)
    print("    空气质量监测数据分析系统")
    print("=" * 60)
    
    generator = AirQualityDataGenerator(num_records=100000, num_stations=10)
    df = generator.generate_data()
    
    df = AQICalculator.add_aqi_to_dataframe(df)
    
    df = DataCleaner.clean_data(df)
    
    analyzer = StatisticalAnalyzer(df)
    analysis_results = analyzer.run_all_analysis()
    
    visualizer = Visualizer(analysis_results)
    visualizer.generate_all_plots()
    
    print("\n" + "=" * 60)
    print("    分析完成！")
    print("=" * 60)
    print("\n生成的文件：")
    print("  1. monthly_trend.png - 污染物月度浓度趋势折线图")
    print("  2. seasonal_distribution.png - 按季空气质量等级分布堆叠柱状图")
    print("  3. primary_pollutant_pie.png - 首要污染物分布饼图")
    print("  4. station_aqi_ranking.png - 监测站点平均AQI排名水平柱状图")
    print("\n数据已成功分析并可视化！")
    
    return df, analysis_results


if __name__ == '__main__':
    df, results = main()
