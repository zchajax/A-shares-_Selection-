"""
回归测试：行情页涨跌停、炸板、连板梯队与涨跌幅分布 10 档精确分类校验
覆盖历史复盘 Bug：
  1. 双创(20%)/北交所(30%)涨 >9.9% 未封板个股严禁误计入直方图『涨停』(2026-11-27 周五 460 家涨停误显 1429 家)；
  2. ST/+5% 真实封板股必须归入『涨停』而非『涨2~5』；注册制前5日 N/C 无涨跌幅新股不计涨跌停；
  3. 平盘股 (0.00%) 严禁落入『跌0~2』，且 sum(10档) + flat == total == up + down + flat；
  4. 东财涨停池/炸板池任一或全部超时断连时，快照+本地日线兜底准确产出 zt_count / zb_count / seal_rate / max_board / ladder；
  5. 创业板 2020-08-24 前 10% 与改革后 20% 历史回测涨跌停幅度精确区分。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.data import database as db
from app.data import market as market_data
from app.strategy import protocol as proto


def _trade_tables_hash() -> str:
    h = hashlib.sha256()
    with db.get_conn() as conn:
        for tbl in ("paper_account", "paper_positions", "paper_orders", "paper_trades"):
            rows = conn.execute(f"SELECT * FROM {tbl}").fetchall()
            h.update(json.dumps([list(r) for r in rows], ensure_ascii=False, default=str).encode("utf-8"))
    return h.hexdigest()


def test_unit_board_rules() -> None:
    # 1. 创业板涨 12.5% 未封板 -> 涨7+，绝非涨停
    q_cyb_mid = {
        "name": "特锐德", "price": 11.25, "prev_close": 10.00, "high": 11.50,
        "chg_pct": 12.50, "up_limit": 12.00, "down_limit": 8.00, "stale": False,
    }
    st, zb, is_st = market_data.classify_limit_state("300001", q_cyb_mid, "2026-11-27")
    assert st == "" and not zb and not is_st
    assert market_data._classify_updown_bin("300001", q_cyb_mid, "2026-11-27") == "涨7+"

    # 2. 科创板曾摸 20% 涨停后回落至 +14% -> 炸板 + 涨7+
    q_kcb_zb = {
        "name": "中芯国际", "price": 57.00, "prev_close": 50.00, "high": 60.00,
        "chg_pct": 14.00, "up_limit": 60.00, "down_limit": 40.00, "stale": False,
    }
    st, zb, _ = market_data.classify_limit_state("688981", q_kcb_zb, "2026-11-27")
    assert st == "" and zb is True
    assert market_data._classify_updown_bin("688981", q_kcb_zb, "2026-11-27") == "涨7+"

    # 3. 北交所涨 22% 未封 30% 板 -> 涨7+；封住 30% -> 涨停
    q_bse_mid = {
        "name": "贝特瑞", "price": 12.20, "prev_close": 10.00, "high": 12.50,
        "chg_pct": 22.00, "up_limit": 13.00, "down_limit": 7.00, "stale": False,
    }
    assert market_data._classify_updown_bin("920185", q_bse_mid, "2026-11-27") == "涨7+"
    q_bse_zt = dict(q_bse_mid, price=13.00, high=13.00, chg_pct=30.00)
    assert market_data._classify_updown_bin("920185", q_bse_zt, "2026-11-27") == "涨停"

    # 4. ST 股 +5.0% 封涨停 -> 必须进『涨停』而非『涨2~5』
    q_st_zt = {
        "name": "*ST示例", "price": 4.20, "prev_close": 4.00, "high": 4.20,
        "chg_pct": 5.00, "up_limit": 4.20, "down_limit": 3.80, "stale": False,
    }
    st, zb, is_st = market_data.classify_limit_state("600001", q_st_zt, "2026-11-27")
    assert st == "limit_up" and not zb and is_st
    assert market_data._classify_updown_bin("600001", q_st_zt, "2026-11-27") == "涨停"

    # 5. 注册制上市前5日 N/C 新股暴涨 +180% -> 无涨跌幅限制，归『涨7+』而非『涨停』
    q_ipo = {
        "name": "N新股", "price": 28.00, "prev_close": 10.00, "high": 30.00,
        "chg_pct": 180.0, "up_limit": 0.0, "down_limit": 0.0, "stale": False,
    }
    assert market_data._classify_updown_bin("301999", q_ipo, "2026-11-27") == "涨7+"

    # 6. 平盘股 0.00% -> 不进『跌0~2』也不进『涨0~2』
    q_flat = {
        "name": "平安银行", "price": 10.00, "prev_close": 10.00, "high": 10.05,
        "chg_pct": 0.0, "up_limit": 11.00, "down_limit": 9.00, "stale": False,
    }
    assert market_data._classify_updown_bin("000001", q_flat, "2026-11-27") == "平盘"

    # 7. 创业板历史涨跌停制切换 (2020-08-24)
    assert proto.limit_ratio("300001", "2020-08-21") == 0.10
    assert proto.limit_ratio("300001", "2020-08-24") == 0.20
    assert proto.limit_ratio("300001") == 0.20
    arr = proto.limit_ratio_array("300750", ["2019-12-31", "2020-08-21", "2020-08-24", "2026-11-30"])
    assert list(arr) == [0.10, 0.10, 0.20, 0.20]
    print("[PASS] 1. 板块涨跌停规则与边界单元测试通过")


def test_friday_20261127_reproduction() -> None:
    """用数据库 2026-11-27 真实全市场日线重现上周五盘面，核验 >9.9% 共 1400+ 家时直方图精准识别 ~460 家涨停。"""
    slist = db.load_stock_list()
    name_map = dict(zip(slist["code"].astype(str).str.zfill(6), slist["name"].astype(str))) if slist is not None and not slist.empty else {}
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT cur.code, prev.close AS prev_c, cur.open, cur.high, cur.low, cur.close, cur.volume
            FROM daily_kline cur
            JOIN daily_kline prev ON cur.code = prev.code AND prev.date = '2026-11-26'
            WHERE cur.date = '2026-11-27'
            """
        ).fetchall()
    assert len(rows) >= 5000, f"expected >=5000 rows on 2026-11-27, got {len(rows)}"

    mock_spot = {}
    gt_99_cnt = 0
    for code, prev_c, o_p, h_p, l_p, c_p, vol in rows:
        c_str = str(code).zfill(6)
        if not prev_c or prev_c <= 0 or not c_p or c_p <= 0:
            continue
        stale = bool(vol is not None and float(vol) <= 0)
        chg = (float(c_p) / float(prev_c) - 1.0) * 100.0
        if not stale and chg > 9.9:
            gt_99_cnt += 1
        mock_spot[c_str] = {
            "name": name_map.get(c_str, ""),
            "price": float(c_p),
            "prev_close": float(prev_c),
            "open": float(o_p or c_p),
            "high": float(h_p or c_p),
            "low": float(l_p or c_p),
            "chg_pct": round(chg, 2),
            "up_limit": None,
            "down_limit": None,
            "stale": stale,
            "ts": "20261127150000",
        }

    with mock.patch.object(market_data, "_shared_spot", return_value=mock_spot):
        market_data._UPDOWN_DIST_CACHE["ts"] = 0.0
        dist_fri = market_data.fetch_updown_dist()
        act_fri = market_data._activity_from_spot(mock_spot)

    bin_map = dict(dist_fri["bins"])
    zt_bar = bin_map["涨停"]
    dt_bar = bin_map["跌停"]
    sum_bins = sum(bin_map.values())
    assert gt_99_cnt > 1300, f"expected >1300 stocks with chg>9.9% on 2026-11-27, got {gt_99_cnt}"
    assert 400 <= zt_bar <= 520, f"expected ~460 real limit-ups on Friday 2026-11-27, got {zt_bar}"
    assert zt_bar == int(act_fri["涨停"]), f"dist zt={zt_bar} != act zt={act_fri['涨停']}"
    assert dt_bar == int(act_fri["跌停"]), f"dist dt={dt_bar} != act dt={act_fri['跌停']}"
    assert sum_bins + dist_fri["flat"] == dist_fri["total"], (
        f"partition mismatch: sum_bins={sum_bins} + flat={dist_fri['flat']} != total={dist_fri['total']}"
    )
    print(
        f"[PASS] 2. 上周五(2026-11-27)全市场真实复盘通过：涨幅>9.9%共 {gt_99_cnt} 家 | "
        f"修复后直方图『涨停』={zt_bar} 家 (与市场情绪 {int(act_fri['涨停'])} 家 100% 一致), "
        f"未封板大涨股归入『涨7+』={bin_map['涨7+']} 家, 平盘={dist_fri['flat']} 家零误计"
    )


def test_live_spot_and_offline_ladder_fallback() -> None:
    spot = market_data.force_refresh_spot()
    assert spot and len(spot) >= 5000
    act = market_data.fetch_market_activity()
    dist = market_data.fetch_updown_dist()
    market_data._LIMIT_POOL_CACHE["ts"] = 0.0
    pool_live = market_data.fetch_limit_pool()

    bin_map = dict(dist["bins"])
    assert bin_map["涨停"] == int(act["涨停"]), f"live mismatch: dist={bin_map['涨停']} vs act={act['涨停']}"
    assert bin_map["跌停"] == int(act["跌停"]), f"live dt mismatch: dist={bin_map['跌停']} vs act={act['跌停']}"
    assert dist["up"] == int(act["上涨"]) and dist["down"] == int(act["下跌"]) and dist["flat"] == int(act["平盘"])
    assert sum(bin_map.values()) + dist["flat"] == dist["total"]
    assert pool_live["zt_count"] is not None and pool_live["zb_count"] is not None and pool_live["seal_rate"] is not None

    # 模拟东财涨停池与炸板池双双超时断连，验证纯本地快照+日线连板梯队兜底
    market_data._LIMIT_POOL_CACHE["ts"] = 0.0
    with mock.patch.object(market_data, "_run_bounded", return_value=None):
        pool_fallback = market_data.fetch_limit_pool()

    assert pool_fallback["zt_count"] == int(act["真实涨停"])
    assert pool_fallback["zb_count"] is not None and pool_fallback["zb_count"] >= 0
    assert pool_fallback["seal_rate"] is not None
    assert pool_fallback["max_board"] is not None and pool_fallback["max_board"] >= 2
    assert len(pool_fallback["ladder"]) >= 1
    print(
        f"[PASS] 3. 今日实时盘面与断网兜底校验通过："
        f"涨停={bin_map['涨停']}(非ST={int(act['真实涨停'])}) | 跌停={bin_map['跌停']} | "
        f"在线池(zt={pool_live['zt_count']}, zb={pool_live['zb_count']}, 封板率={pool_live['seal_rate']}%, 最高={pool_live['max_board']}板) | "
        f"纯本地兜底池(zt={pool_fallback['zt_count']}, zb={pool_fallback['zb_count']}, 封板率={pool_fallback['seal_rate']}%, 最高={pool_fallback['max_board']}板, 梯队={pool_fallback['ladder'][:5]})"
    )


if __name__ == "__main__":
    h_before = _trade_tables_hash()
    sc_lines = proto.self_check()
    assert all(line.startswith("PASS ") for line in sc_lines), f"protocol.self_check() failed: {sc_lines}"
    test_unit_board_rules()
    test_friday_20261127_reproduction()
    test_live_spot_and_offline_ladder_fallback()
    h_after = _trade_tables_hash()
    assert h_before == h_after, f"Trading tables mutated! {h_before} != {h_after}"
    print(f"[ALL PASS] 实盘交易表 SHA-256 零变动校验通过: {h_after[:16]}...")
