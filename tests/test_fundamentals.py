import pandas as pd

from src.fundamentals import merge_fundamentals


def test_roe_waits_for_update_and_does_not_revert_to_old_report():
    dates = pd.to_datetime(["2024-04-01", "2024-04-02", "2024-04-03", "2024-04-04"])
    daily = pd.DataFrame({"symbol": ["000001"] * 4, "trade_date": dates})
    valuation = pd.DataFrame({"数据日期": dates, "PE(TTM)": [10.] * 4, "市净率": [1.] * 4})
    financial = pd.DataFrame({
        "REPORT_DATE": ["2023-06-30", "2023-12-31", "2023-09-30"],
        "NOTICE_DATE": ["2023-08-01", "2024-03-01", "2023-10-01"],
        "UPDATE_DATE": ["2023-08-01", "2024-04-02", "2024-04-03"],
        "ROEJQ": [5., 12., 8.],
    })
    merged = merge_fundamentals(daily, valuation, financial)
    assert merged["roe"].tolist() == [5., 5., 12., 12.]
    assert merged["pe"].tolist() == [10.] * 4
    assert (merged["roe_available_date"] < merged["trade_date"]).all()


def test_missing_history_is_not_backfilled():
    daily = pd.DataFrame({"trade_date": pd.to_datetime(["2024-01-01", "2024-04-02"])})
    valuation = pd.DataFrame({"数据日期": ["2024-04-02"], "PE(TTM)": [10.], "市净率": [1.]})
    financial = pd.DataFrame({"REPORT_DATE": ["2023-12-31"], "NOTICE_DATE": ["2024-04-01"],
                              "UPDATE_DATE": ["2024-04-01"], "ROEJQ": [12.]})
    merged = merge_fundamentals(daily, valuation, financial)
    assert merged.loc[0, ["pe", "pb", "roe"]].isna().all()
    assert merged.loc[1, "roe"] == 12.
