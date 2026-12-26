"""下载并补齐 features.parquet 的 PE/PB/ROE；默认复用原表，--refresh 重新下载。"""

import argparse
from pathlib import Path

import akshare as ak
import pandas as pd

from src.fundamentals import merge_fundamentals

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/raw/fundamentals"
FEATURES = ROOT / "data/processed/features.parquet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    supplement(refresh=args.refresh)


def supplement(refresh=False):
    daily = pd.read_parquet(FEATURES)
    daily["symbol"] = daily["symbol"].astype("string").str.zfill(6)
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = []
    for symbol, group in daily.groupby("symbol"):
        tables = {}
        for kind in ["valuation", "financial"]:
            path = CACHE / f"{symbol}_{kind}.parquet"
            if refresh or not path.exists():
                print(f"下载 {symbol} {kind}", flush=True)
                if kind == "valuation":
                    table = ak.stock_value_em(symbol=symbol)
                else:
                    market = "SH" if symbol.startswith("6") else "SZ"
                    table = ak.stock_financial_analysis_indicator_em(
                        symbol=f"{symbol}.{market}", indicator="按报告期",
                    )
                if table.empty:
                    raise ValueError(f"{symbol} {kind} 返回空表")
                table.to_parquet(path, index=False)
            tables[kind] = pd.read_parquet(path)
        merged = merge_fundamentals(group, tables["valuation"], tables["financial"])
        missing = merged[["pe", "pb", "roe"]].isna().sum()
        print(f"{symbol}: {len(merged)}行，缺失 {missing.to_dict()}")
        if missing.any():
            raise ValueError(f"{symbol} 基本面覆盖不完整，未覆盖原特征文件")
        frames.append(merged)
    result = pd.concat(frames, ignore_index=True).sort_values(["symbol", "trade_date"])
    if len(result) != len(daily) or result.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("合并后股票-日期记录不一致")
    backup = FEATURES.with_name("features_before_fundamentals.parquet")
    if not backup.exists():
        daily.to_parquet(backup, index=False)
    result.to_parquet(FEATURES, index=False)
    result.to_csv(FEATURES.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    print(f"已补齐：{FEATURES}；原始特征备份：{backup}")


if __name__ == "__main__":
    main()
