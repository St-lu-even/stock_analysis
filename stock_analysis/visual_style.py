import warnings

import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams


warnings.filterwarnings('ignore')


def setup_chinese_font() -> None:
    plt.style.use('seaborn-v0_8-darkgrid')
    options = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'STHeiti', 'PingFang SC']
    system_fonts = [font.name for font in font_manager.fontManager.ttflist]
    best_font = next((font for font in options if font in system_fonts), None)
    if best_font:
        plt.rcParams['font.sans-serif'] = [best_font]
    plt.rcParams['axes.unicode_minus'] = False
    rcParams['figure.figsize'] = (15, 12)
