import datetime as dt

from .config import AppConfig, default_end_date, default_start_date


def prompt_user_config() -> AppConfig:
    print("\n" + "=" * 30 + " 任务配置 " + "=" * 30)
    stock_code = input(">> 请输入6位股票代码 (如 600519): ").strip()
    stock_name = input(">> 请输入股票名称: ").strip() or f"Stock_{stock_code}"
    start_date = input(">> 起始日期 (默认5年前): ").strip() or default_start_date()
    end_date = input(">> 结束日期 (默认今天): ").strip() or default_end_date()
    return AppConfig(
        stock_code=stock_code,
        stock_name=stock_name,
        start_date=start_date,
        end_date=end_date,
    )


def prompt_data_source_choice() -> str:
    print("\n" + "=" * 30 + " 数据来源选择 " + "=" * 30)
    print("1. 使用已有 dataset_snapshot.csv（不通过 akshare）")
    print("2. 重新通过 akshare 拉取最新数据")
    choice = input(">> 请选择数据来源 (默认1): ").strip() or "1"
    return choice
