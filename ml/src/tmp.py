#!/usr/bin/env python3
"""用户购物行为数据可视化分析"""
import matplotlib.pyplot as plt
import matplotlib
import numpy as np


matplotlib.rcParams['font.sans-serif'] = [
    'SimHei', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ---- 图4：商品类别销量与购买转化率双轴图 ----
categories = ['电子产品','服装鞋帽','食品饮料','家居用品','图书音像',
              '日用百货','运动户外','母婴用品','美妆个护','汽车用品']
buy_cnt = [5678, 4890, 4234, 3456, 3120, 2876, 2567, 2345, 2109, 1876]
buy_rates = [13.09, 12.65, 12.98, 11.23, 13.52,
             10.87, 11.45, 15.32, 12.10, 10.98]

fig4, ax4a = plt.subplots(figsize=(12, 6))
import numpy as np
color_bars = plt.cm.Blues(np.linspace(0.4, 0.9, len(categories)))
bars = ax4a.bar(categories, buy_cnt, color=color_bars,
                edgecolor='white', width=0.65)
ax4a.set_xlabel('商品类别', fontsize=12)
ax4a.set_ylabel('购买数量', fontsize=12, color='#2E86AB')
ax4a.tick_params(axis='y', labelcolor='#2E86AB')
ax4a.set_xticklabels(categories, rotation=30, ha='right')
# 第二坐标轴：购买转化率折线
ax4b = ax4a.twinx()
ax4b.plot(categories, buy_rates, 'D-', color='#D64045', linewidth=2.5,
          markersize=8, markerfacecolor='white', markeredgewidth=2)
ax4b.set_ylabel('购买转化率 (%)', fontsize=12, color='#D64045')
ax4b.tick_params(axis='y', labelcolor='#D64045')
ax4b.set_ylim(8, 18)
ax4a.set_title('商品类别销量与购买转化率', fontsize=16, fontweight='bold', pad=15)
ax4a.grid(axis='y', alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('fig4_category_combo.png', dpi=150, bbox_inches='tight')
plt.close()
