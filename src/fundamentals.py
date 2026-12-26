"""历史估值与财务指标合并；不将后续更新的财务值回填至旧公告日。"""

import numpy as np
import pandas as pd


def merge_fundamentals(daily, valuation, financial):
    """单股票合并。PE=TTM，PB=MRQ，ROE=报告期累计加权ROE（百分数）。"""
    data = daily.drop(columns=[
        "pe", "pb", "roe", "roe_report_date", "roe_notice_date",
        "roe_update_date", "roe_available_date",
    ], errors="ignore").copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"]).dt.normalize().astype("datetime64[ns]")
    value = valuation.rename(columns={
        "数据日期": "trade_date", "PE(TTM)": "pe", "市净率": "pb",
    })[["trade_date", "pe", "pb"]].copy()
    value["trade_date"] = pd.to_datetime(value["trade_date"]).dt.normalize()
    data = data.merge(value, on="trade_date", how="left", validate="many_to_one")

    reports = financial.rename(columns={
        "REPORT_DATE": "roe_report_date", "NOTICE_DATE": "roe_notice_date",
        "UPDATE_DATE": "roe_update_date", "ROEJQ": "roe",
    })[["roe_report_date", "roe_notice_date", "roe_update_date", "roe"]].copy()
    for col in ["roe_report_date", "roe_notice_date", "roe_update_date"]:
        reports[col] = pd.to_datetime(reports[col], errors="raise").dt.normalize().astype("datetime64[ns]")
    reports["roe_available_date"] = reports[[
        "roe_notice_date", "roe_update_date",
    ]].max(axis=1)
    reports["roe"] = pd.to_numeric(reports["roe"], errors="coerce")
    reports = reports.dropna(subset=[
        "roe_report_date", "roe_notice_date", "roe_available_date", "roe",
    ])
    if (reports["roe_report_date"] > reports["roe_available_date"]).any():
        raise ValueError("财务报告期晚于可用日期")
    reports = reports.sort_values(["roe_available_date", "roe_report_date"])
    # 旧报告的后续修订不能覆盖已经可用的新报告。
    reports = reports.loc[
        reports["roe_report_date"].eq(reports["roe_report_date"].cummax())
    ].drop_duplicates("roe_available_date", keep="last")
    if reports.empty:
        raise ValueError("没有包含披露日期的有效ROE记录")
    result = pd.merge_asof(
        data.sort_values("trade_date"), reports,
        left_on="trade_date", right_on="roe_available_date",
        direction="backward", allow_exact_matches=False,
    )
    for col in ["pe", "pb", "roe"]:
        result[col] = pd.to_numeric(result[col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan,
        )
    return result
