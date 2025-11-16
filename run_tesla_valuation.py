#!/usr/bin/env python3
"""
TSLA Valuation — One-file project
---------------------------------
What it does:
- Downloads Tesla (TSLA) fundamentals from the SEC "companyfacts" API
- Pulls prices (TSLA, SPY) from Yahoo Finance
- Builds a simple, transparent 5-year driver-based forecast
- Computes WACC (CAPM) with a beta estimated vs SPY
- Runs a DCF (perpetuity + EBIT exit multiple)
- Creates a tiny peer comps sanity-check
- Saves CSVs and charts into ./outputs

Designed to be beginner friendly – all in one file with heavy comments.
"""

import os, json, math, requests, textwrap
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# ---------- USER KNOBS (change these if you want) ----------

TICKER = "TSLA"
CIK10  = "0001318605"   # Tesla, Inc. zero-padded CIK for SEC API
USER_AGENT = "Your Name (you@example.com)"  # put your email/identifier (SEC courtesy)

# Base valuation assumptions
RISK_FREE                = 0.043   # 10Y UST (update when you run)
EQUITY_RISK_PREMIUM      = 0.055   # long-run ERP
BASE_TAX_RATE            = 0.18    # normalized TESLA effective tax
BASE_TERMINAL_G          = 0.025   # long-run GDP-ish growth
BASE_EXIT_MULTIPLE_EBIT  = 18.0    # exit EV/EBIT multiple
FORECAST_YEARS           = 5
# Default shares assumption used only if no SEC or market data available
DEFAULT_ASSUMED_SHARES   = 1_000_000_000  # 1.0 billion shares (changeable)

# For comps (quick sanity peer set; to be simple we’ll use EV/Sales)
PEERS_LEGACY = ["GM", "F", "TM", "HMC", "STLA", "VWAGY"]
PEERS_EV     = ["RIVN", "LCID", "XPEV", "LI", "NIO", "BYDDF"]

# ---------- OUTPUT FOLDERS ----------

OUT_DIR = "outputs"
CHART_DIR = os.path.join(OUT_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# ---------- SEC HELPERS ----------

def sec_companyfacts_url(cik10: str) -> str:
    return f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"

def fetch_companyfacts(cik10: str) -> Dict:
    resp = requests.get(sec_companyfacts_url(cik10),
                        headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    return resp.json()

def _extract_usgaap(facts: Dict, tag: str, units: str = "USD", full_year_only: bool = True) -> pd.DataFrame:
    """
    Returns a tidy DF with columns: fy, fp, end, val
    Chooses US-GAAP tag 'tag' in units 'USD'.
    """
    try:
        items = facts["facts"]["us-gaap"][tag]["units"][units]
    except KeyError:
        return pd.DataFrame(columns=["fy", "fp", "end", "val"])
    df = pd.DataFrame(items)[["fy","fp","end","val"]]
    if full_year_only:
        df = df[df["fp"] == "FY"]
    # Keep last observation per FY (sometimes multiple within FY)
    df = df.sort_values(["fy","end"]).drop_duplicates(subset=["fy"], keep="last")
    return df

def collect_core_series(facts: Dict) -> pd.DataFrame:
    """
    Pulls the core items we need; prefers primary tag and falls back if needed.
    """
    def best(tag, alt=None):
        df = _extract_usgaap(facts, tag)
        if df.empty and alt:
            tmp = _extract_usgaap(facts, alt)
            if not tmp.empty:
                tmp = tmp.rename(columns={"val": tag})
                tmp[tag] = tmp.pop(tag)  # ensure final name is tag
                return tmp
        if not df.empty:
            df = df.rename(columns={"val": tag})
        return df

    pieces = []
    pieces.append(best("Revenues", "SalesRevenueNet"))
    pieces.append(best("OperatingIncomeLoss"))
    pieces.append(best("DepreciationDepletionAndAmortization"))
    pieces.append(best("CapitalExpenditures"))
    pieces.append(best("AssetsCurrent"))
    pieces.append(best("LiabilitiesCurrent"))
    pieces.append(best("CommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"))
    pieces.append(best("CashAndCashEquivalentsAtCarryingValue"))
    pieces.append(best("DebtCurrent"))
    pieces.append(best("LongTermDebtNoncurrent"))
    pieces = [p for p in pieces if p is not None and not p.empty]

    # Merge on fy/fp/end
    core = None
    for df in pieces:
        core = df if core is None else core.merge(df, on=["fy","fp","end"], how="outer")
    if core is None:
        return pd.DataFrame()
    core = core.sort_values("fy").reset_index(drop=True)
    return core

# ---------- PRICE/BETA HELPERS ----------

def fetch_price_history(ticker: str, period="10y") -> pd.DataFrame:
    t = yf.Ticker(ticker)
    hist = t.history(period=period, auto_adjust=True)
    return hist

def estimate_beta_vs_spy(ticker: str, years: int = 5) -> float:
    """
    Simple beta estimate: regress daily returns of ticker against SPY last N years.
    If anything goes wrong, return a reasonable default.
    """
    try:
        a = yf.download(ticker, period=f"{years}y")["Adj Close"].pct_change().dropna()
        b = yf.download("SPY",   period=f"{years}y")["Adj Close"].pct_change().dropna()
        if a.empty or b.empty:
            return 1.5
        df = pd.concat([a, b], axis=1).dropna()
        if df.shape[0] < 10:
            return 1.5
        df.columns = ["asset","spy"]
        cov = np.cov(df["asset"], df["spy"])[0,1]
        var = np.var(df["spy"])
        beta = float(cov / var) if var > 0 else 1.5
        # keep TSLA beta in a “reasonable” band to avoid nonsense
        return min(max(beta, 1.2), 2.2)
    except Exception:
        return 1.5

def latest_market_cap(ticker: str) -> float:
    try:
        t = yf.Ticker(ticker)
        info = t.fast_info if hasattr(t, "fast_info") else (t.info if hasattr(t, "info") else {})
        # yfinance fast_info uses market_cap or marketCap depending on version
        mc = info.get("market_cap") or info.get("marketCap") or info.get("marketCapRaw") if isinstance(info, dict) else None
        if mc is None:
            # try older.info
            try:
                info2 = t.info if hasattr(t, "info") else {}
                mc = info2.get("marketCap") or info2.get("market_cap")
            except Exception:
                mc = None
        return float(mc or 0.0)
    except Exception:
        return 0.0

# ---------- HISTORICAL TABLE ----------

def build_historical(core: pd.DataFrame) -> pd.DataFrame:
    """
    Build a clean historical dataset with derived fields.
    """
    keep_cols = [c for c in [
        "fy","end","Revenues","OperatingIncomeLoss",
        "DepreciationDepletionAndAmortization","CapitalExpenditures",
        "AssetsCurrent","LiabilitiesCurrent",
        "CommonStockSharesOutstanding",
        "CashAndCashEquivalentsAtCarryingValue",
        "DebtCurrent","LongTermDebtNoncurrent"
    ] if c in core.columns]
    df = core[keep_cols].copy().sort_values("fy")

    # Derived — be defensive if some SEC tags are missing
    df["EBIT"] = df["OperatingIncomeLoss"] if "OperatingIncomeLoss" in df.columns else np.nan
    df["DA"] = df["DepreciationDepletionAndAmortization"].abs() if "DepreciationDepletionAndAmortization" in df.columns else np.nan
    df["CapEx"] = df["CapitalExpenditures"].abs() if "CapitalExpenditures" in df.columns else np.nan
    if "AssetsCurrent" in df.columns and "LiabilitiesCurrent" in df.columns:
        df["NWC"] = df["AssetsCurrent"].fillna(0) - df["LiabilitiesCurrent"].fillna(0)
        df["dNWC"] = df["NWC"].diff().fillna(0)
    else:
        df["NWC"] = np.nan
        df["dNWC"] = np.nan
    # Debt may be split; sum whatever exists
    debt_cols = [c for c in ("DebtCurrent", "LongTermDebtNoncurrent") if c in df.columns]
    df["Debt"] = df[debt_cols].sum(axis=1, skipna=True) if debt_cols else 0.0
    if "CashAndCashEquivalentsAtCarryingValue" in df.columns:
        df["NetDebt"] = df["Debt"] - df["CashAndCashEquivalentsAtCarryingValue"].fillna(0)
    else:
        df["NetDebt"] = df["Debt"]
    return df

# ---------- FORECAST ENGINE ----------

@dataclass
class ForecastParams:
    rev_cagr_start: float
    rev_cagr_end: float
    ebit_margin_start: float
    ebit_margin_end: float
    da_rev: float
    capex_rev_start: float
    capex_rev_end: float
    nwc_rev_floor: float
    tax_rate: float = BASE_TAX_RATE
    years: int = FORECAST_YEARS

def trailing_ratios(hist: pd.DataFrame) -> Dict[str, float]:
    out = {}
    # 3-year CAGR (if enough data), capped between 10% and 35% for Tesla
    if len(hist) >= 4:
        out["rev_cagr_3"] = (hist["Revenues"].iloc[-1] / hist["Revenues"].iloc[-4])**(1/3) - 1
        out["rev_cagr_3"] = float(np.clip(out["rev_cagr_3"], 0.10, 0.35))
    else:
        out["rev_cagr_3"] = 0.20
    # use nan-aware means and provide sensible defaults if data is missing
    def safe_mean(series, default=0.0):
        try:
            v = float(np.nanmean(series.tail(3)))
            if np.isnan(v):
                return default
            return v
        except Exception:
            return default

    out["ebit_margin"] = safe_mean(hist["EBIT"] / hist["Revenues"], default=0.10)
    out["da_rev"]      = safe_mean(hist.get("DA") / hist["Revenues"], default=0.07)
    out["capex_rev"]   = safe_mean(hist.get("CapEx")/ hist["Revenues"], default=0.08)
    out["nwc_rev"]     = safe_mean(hist.get("NWC")  / hist["Revenues"], default=0.02)
    return out

def build_forecast(hist: pd.DataFrame, params: ForecastParams) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    last_year = int(hist["fy"].iloc[-1])
    last_rev  = float(hist["Revenues"].iloc[-1])
    last_nwc  = float(hist["NWC"].iloc[-1])

    # linear paths for key drivers
    g_path     = np.linspace(params.rev_cagr_start, params.rev_cagr_end, params.years)
    ebit_path  = np.linspace(params.ebit_margin_start, params.ebit_margin_end, params.years)
    capex_path = np.linspace(params.capex_rev_start,  params.capex_rev_end,  params.years)
    # NWC as % of sales: keep at trailing but respect a floor (Tesla can be negative NWC; don’t let it run away)
    nwc_rev_path = np.maximum(params.nwc_rev_floor, params.nwc_rev_floor * np.ones(params.years))
    da_ratio = params.da_rev

    rows=[]
    rev = last_rev
    prev_nwc = last_nwc
    for i in range(params.years):
        fy = last_year + (i+1)
        rev = rev * (1 + g_path[i])
        ebit = rev * ebit_path[i]
        da   = rev * da_ratio
        capx = rev * capex_path[i]
        nwc  = rev * nwc_rev_path[i]
        dNWC = nwc - prev_nwc
        nopat = ebit * (1 - params.tax_rate)
        fcff  = nopat + da - capx - dNWC

        rows.append(dict(fy=fy, Revenues=rev, EBIT=ebit, DA=da, CapEx=capx,
                         NWC=nwc, dNWC=dNWC, NOPAT=nopat, FCFF=fcff))
        prev_nwc = nwc

    fwd = pd.DataFrame(rows)
    paths = dict(g=g_path, ebit_margin=ebit_path, capex_rev=capex_path, nwc_rev=nwc_rev_path)
    return fwd, paths

# ---------- WACC ----------

def compute_wacc(hist: pd.DataFrame, beta: float) -> Tuple[float, Dict[str, float]]:
    re = RISK_FREE + beta * EQUITY_RISK_PREMIUM                # cost of equity
    rd_pre = 0.065                                             # rough pre-tax cost of debt for TSLA
    rd = rd_pre * (1 - BASE_TAX_RATE)                          # after-tax cost of debt
    equity_mv = latest_market_cap(TICKER)
    net_debt = max(float(hist["NetDebt"].iloc[-1]), 0.0)       # treat negative net debt as 0 in weights
    ev = equity_mv + net_debt
    we = equity_mv / ev if ev > 0 else 0.9
    wd = net_debt  / ev if ev > 0 else 0.1
    wacc = we*re + wd*rd
    return wacc, dict(Re=re, Rd=rd, We=we, Wd=wd, EquityMV=equity_mv, NetDebt=net_debt)

# ---------- DCF ----------

def pv_of_series(values: np.ndarray, rate: float) -> float:
    years = np.arange(1, len(values)+1)
    return float(np.sum(values / (1 + rate)**years))

def terminal_value_perp(last_fcff: float, wacc: float, g: float) -> float:
    if g >= wacc:
        g = wacc - 0.001
    return float(last_fcff * (1 + g) / (wacc - g))

def terminal_value_multiple(ebit_last: float, multiple: float) -> float:
    return float(ebit_last * multiple)

def dcf_perpetuity(hist: pd.DataFrame, fwd: pd.DataFrame, wacc: float, g: float) -> Dict[str, float]:
    pv_fcff = pv_of_series(fwd["FCFF"].values, wacc)
    tv = terminal_value_perp(float(fwd["FCFF"].iloc[-1]), wacc, g)
    pv_tv = tv / (1 + wacc)**len(fwd)
    ev = pv_fcff + pv_tv
    net_debt = float(hist["NetDebt"].iloc[-1])
    equity = ev - net_debt
    shares = np.nan
    try:
        if "CommonStockSharesOutstanding" in hist.columns and pd.notna(hist["CommonStockSharesOutstanding"].iloc[-1]):
            shares = float(hist["CommonStockSharesOutstanding"].iloc[-1])
    except Exception:
        shares = np.nan

    # if shares missing, try to estimate from market cap / last price
    if not shares or (isinstance(shares, float) and np.isnan(shares)):
        try:
            mc = latest_market_cap(TICKER)
            last = None
            # try yfinance quick look
            try:
                t = yf.Ticker(TICKER)
                info = t.fast_info if hasattr(t, "fast_info") else (t.info if hasattr(t, "info") else {})
                last = info.get("last_price") or info.get("previousClose")
            except Exception:
                last = None
            # try recent history
            if not last:
                try:
                    histp = yf.Ticker(TICKER).history(period="90d")
                    if histp is not None and not histp.empty:
                        last = float(histp["Close"].dropna().iloc[-1])
                except Exception:
                    last = None
            # try cached CSV in outputs
            if (not last) and os.path.exists(os.path.join(OUT_DIR, f"prices_{TICKER}.csv")):
                try:
                    p = pd.read_csv(os.path.join(OUT_DIR, f"prices_{TICKER}.csv"), index_col=0, parse_dates=True)
                    if "Close" in p.columns:
                        last = float(p["Close"].dropna().iloc[-1])
                except Exception:
                    last = None

            if mc and last and last > 0:
                shares = mc / last
        except Exception:
            shares = np.nan

    shares_assumed = False
    if not shares or (isinstance(shares, float) and np.isnan(shares)):
        # final fallback: assume a default shares count so we can show per-share metrics
        shares = float(DEFAULT_ASSUMED_SHARES)
        shares_assumed = True

    price = equity / shares if shares and shares>0 else np.nan
    return dict(EV=ev, PV_FCFF=pv_fcff, PV_TV=pv_tv, TV=tv, Equity=equity, Shares=shares, Price=price, SharesAssumed=shares_assumed)

def dcf_exit_multiple(hist: pd.DataFrame, fwd: pd.DataFrame, wacc: float, exit_mult_ebit: float) -> Dict[str, float]:
    pv_fcff = pv_of_series(fwd["FCFF"].values, wacc)
    ebit_last = float(fwd["EBIT"].iloc[-1])
    tv = terminal_value_multiple(ebit_last, exit_mult_ebit)
    pv_tv = tv / (1 + wacc)**len(fwd)
    ev = pv_fcff + pv_tv
    net_debt = float(hist["NetDebt"].iloc[-1])
    equity = ev - net_debt
    shares = np.nan
    try:
        if "CommonStockSharesOutstanding" in hist.columns and pd.notna(hist["CommonStockSharesOutstanding"].iloc[-1]):
            shares = float(hist["CommonStockSharesOutstanding"].iloc[-1])
    except Exception:
        shares = np.nan

    # attempt same market-cap / last-price estimation as fallback
    if not shares or (isinstance(shares, float) and np.isnan(shares)):
        try:
            mc = latest_market_cap(TICKER)
            last = None
            try:
                t = yf.Ticker(TICKER)
                info = t.fast_info if hasattr(t, "fast_info") else (t.info if hasattr(t, "info") else {})
                last = info.get("last_price") or info.get("previousClose")
            except Exception:
                last = None
            if not last:
                try:
                    histp = yf.Ticker(TICKER).history(period="90d")
                    if histp is not None and not histp.empty:
                        last = float(histp["Close"].dropna().iloc[-1])
                except Exception:
                    last = None
            if (not last) and os.path.exists(os.path.join(OUT_DIR, f"prices_{TICKER}.csv")):
                try:
                    p = pd.read_csv(os.path.join(OUT_DIR, f"prices_{TICKER}.csv"), index_col=0, parse_dates=True)
                    if "Close" in p.columns:
                        last = float(p["Close"].dropna().iloc[-1])
                except Exception:
                    last = None
            if mc and last and last > 0:
                shares = mc / last
        except Exception:
            shares = np.nan

    shares_assumed = False
    if not shares or (isinstance(shares, float) and np.isnan(shares)):
        shares = float(DEFAULT_ASSUMED_SHARES)
        shares_assumed = True

    price = equity / shares if shares and shares>0 else np.nan
    return dict(EV=ev, PV_FCFF=pv_fcff, PV_TV=pv_tv, TV=tv, Equity=equity, Shares=shares, Price=price, SharesAssumed=shares_assumed)

# ---------- COMPS (quick EV/Sales sanity) ----------

def peers_evsales_price(ticker: str, peers: List[str]) -> Tuple[pd.DataFrame, float]:
    """
    For quick sanity, compute EV/Sales median across peers using:
      EV = Market Cap + Net Debt (we don't dig each peer's debt here – simple check)
    Sales = last FY Revenues from SEC facts
    Then apply to TSLA Revenue to get implied EV and implied price.
    """
    rows=[]
    for t in peers:
        try:
            cik = yf.Ticker(t).info.get("symbol", t)  # we don't need CIK here for quick version
            mcap = latest_market_cap(t)
            # fetch last FY revenues via SEC facts
            # to get CIK, we can hit the mapping endpoint, but for brevity, try yfinance 'financials' fallback
            # yfinance financials can be sparse; if missing, skip.
            fin = yf.Ticker(t).financials
            if fin is None or fin.empty:
                continue
            # financials columns are TTM or FY dates; take last column sum of "Total Revenue" if present
            if "Total Revenue" in fin.index and len(fin.columns) > 0:
                sales = float(fin.loc["Total Revenue"].iloc[0])
            else:
                continue
            # assume net debt ~ 0 for many mega caps in quick sanity; keep non-negative
            ev = max(mcap, 0.0)
            if sales and sales>0:
                ev_sales = ev / sales
                rows.append(dict(ticker=t, MarketCap=mcap, Sales=sales, EV=ev, EV_Sales=ev_sales))
        except Exception:
            continue

    df = pd.DataFrame(rows)
    if df.empty:
        return df, np.nan

    median_mult = df["EV_Sales"].median()
    # apply to TSLA (use Yahoo financials for consistency here)
    tsla_fin = yf.Ticker(ticker).financials
    if tsla_fin is None or tsla_fin.empty or "Total Revenue" not in tsla_fin.index:
        return df, np.nan
    tsla_sales = float(tsla_fin.loc["Total Revenue"].iloc[0])
    implied_ev = median_mult * tsla_sales
    tsla_mcap = latest_market_cap(ticker)
    # use Yahoo shares (approx) -> price = Equity / shares
    shares_est = tsla_mcap / yf.Ticker(ticker).fast_info.get("last_price", 1.0)
    equity = implied_ev  # ignoring net debt for quick sanity view
    price = equity / shares_est if shares_est>0 else np.nan
    return df, float(price)

# ---------- PLOTTING ----------

def plot_history(hist: pd.DataFrame) -> str:
    p = os.path.join(CHART_DIR, "history.png")
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(hist["fy"], hist["Revenues"]/1e9, label="Revenue (USD B)")
    ax.plot(hist["fy"], hist["EBIT"]/1e9,     label="EBIT (USD B)")
    ax.set_title("Tesla – Revenue & EBIT (FY)")
    ax.set_xlabel("Fiscal year")
    ax.legend()
    fig.tight_layout(); fig.savefig(p, dpi=140); plt.close(fig)
    return p

def plot_fcff(fwd: pd.DataFrame) -> str:
    p = os.path.join(CHART_DIR, "fcff.png")
    fig, ax = plt.subplots(figsize=(7,4))
    ax.bar(fwd["fy"].astype(int).astype(str), fwd["FCFF"]/1e9)
    ax.set_title("Forecast FCFF (USD B)")
    ax.set_xlabel("Fiscal year")
    fig.tight_layout(); fig.savefig(p, dpi=140); plt.close(fig)
    return p

def plot_football_field(values: Dict[str, float]) -> str:
    p = os.path.join(CHART_DIR, "football_field.png")
    labels = list(values.keys()); vals = list(values.values())
    # Filter out NaN/None values for plotting
    import math
    numeric = [(lab, v) for lab, v in zip(labels, vals) if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not numeric:
        # nothing to plot — create an empty placeholder
        fig, ax = plt.subplots(figsize=(7,4))
        ax.text(0.5, 0.5, "No numeric valuation outputs to display", ha="center", va="center")
        fig.tight_layout(); fig.savefig(p, dpi=140); plt.close(fig)
        return p
    labels, vals = zip(*numeric)
    lo = [min(vals)] * len(vals)
    fig, ax = plt.subplots(figsize=(7,4))
    ax.hlines(range(len(vals)), lo, vals, linewidth=6)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels)
    ax.set_title("Valuation – Football Field (Implied Price)")
    xlo, xhi = float(min(vals) * 0.9), float(max(vals) * 1.1)
    # protect against degenerate range
    if not (np.isfinite(xlo) and np.isfinite(xhi)):
        xlo, xhi = 0.0, 1.0
    if xlo == xhi:
        if xhi != 0:
            xlo, xhi = xlo * 0.9, xhi * 1.1
        else:
            xlo, xhi = 0.0, 1.0
    ax.set_xlim(xlo, xhi)
    fig.tight_layout(); fig.savefig(p, dpi=140); plt.close(fig)
    return p

# ---------- MAIN PIPELINE ----------

def main():
    # 1) SEC facts
    facts = fetch_companyfacts(CIK10)
    core = collect_core_series(facts)
    if core.empty:
        raise SystemExit("Could not fetch SEC facts – try again later or check your USER_AGENT.")
    hist = build_historical(core)
    hist.to_csv(os.path.join(OUT_DIR, "historical.csv"), index=False)

    # 2) Forecast parameters (Tesla-specific, but simple + reasonable)
    ratios = trailing_ratios(hist)
    params = ForecastParams(
        rev_cagr_start = ratios["rev_cagr_3"],  # start at recent CAGR (capped)
        rev_cagr_end   = 0.08,                  # fade to 8% by year 5
        ebit_margin_start = ratios["ebit_margin"],
        ebit_margin_end   = max(min(ratios["ebit_margin"] + 0.03, 0.14), 0.08),  # drift toward 8–14%
        da_rev = ratios["da_rev"],
        capex_rev_start = max(ratios["capex_rev"], 0.08), # keep capex elevated early
        capex_rev_end   = 0.07,
        nwc_rev_floor   = max(ratios["nwc_rev"], -0.05),  # don’t let NWC/Rev fall below -5%
        tax_rate = BASE_TAX_RATE,
        years = FORECAST_YEARS
    )
    fwd, paths = build_forecast(hist, params)
    fwd.to_csv(os.path.join(OUT_DIR, "forecast.csv"), index=False)

    # 3) WACC
    beta = estimate_beta_vs_spy(TICKER, years=5)
    wacc, parts = compute_wacc(hist, beta)

    # 4) DCF valuations
    dcf_perp_res = dcf_perpetuity(hist, fwd, wacc, BASE_TERMINAL_G)
    dcf_mult_res = dcf_exit_multiple(hist, fwd, wacc, BASE_EXIT_MULTIPLE_EBIT)

    # 5) Sensitivity (perpetuity): WACC x g
    w_range = np.round(np.linspace(max(wacc-0.02, 0.06), wacc+0.02, 5), 4)
    g_range = np.array([0.015, 0.02, 0.025, 0.03, 0.035])
    sens = []
    for w in w_range:
        row=[]
        for g in g_range:
            r = dcf_perpetuity(hist, fwd, w, g)
            row.append(r["Price"])
        sens.append(row)
    sens_df = pd.DataFrame(sens, index=[f"{w:.1%}" for w in w_range],
                                  columns=[f"{g:.1%}" for g in g_range])
    sens_df.to_csv(os.path.join(OUT_DIR, "sensitivity_perp.csv"))

    # 6) Comps sanity (quick EV/Sales median-based price)
    peers_df_legacy, price_legacy = peers_evsales_price(TICKER, PEERS_LEGACY)
    peers_df_ev,     price_ev     = peers_evsales_price(TICKER, PEERS_EV)

    # 7) Charts
    plot_history(hist)
    plot_fcff(fwd)
    ff_vals = {
        "DCF perp (base)": float(dcf_perp_res["Price"]),
        "DCF perp (low)":  float(dcf_perp_res["Price"]*0.9),
        "DCF perp (high)": float(dcf_perp_res["Price"]*1.1),
        "DCF exit (base)": float(dcf_mult_res["Price"]),
        "Comps EV/Sales (Legacy)": price_legacy if not math.isnan(price_legacy) else 0.0,
        "Comps EV/Sales (EV cohort)": price_ev if not math.isnan(price_ev) else 0.0
    }
    plot_football_field(ff_vals)

    # 8) Write summary
    with open(os.path.join(OUT_DIR, "valuation_summary.txt"), "w") as f:
        f.write("TESLA (TSLA) — DCF + Comps Summary\n")
        f.write("="*60 + "\n\n")
        f.write(f"Beta (vs SPY 5y): {beta:.2f}\n")
        f.write(f"WACC: {wacc:.2%} | Re: {parts['Re']:.2%} | Rd(after tax): {parts['Rd']:.2%}\n")
        f.write(f"Equity MV (yfinance): ${parts['EquityMV'] / 1e9:.1f}B | Net Debt(last FY): ${parts['NetDebt']/1e9:.1f}B\n\n")
        f.write(f"DCF – Perpetuity (g={BASE_TERMINAL_G:.2%}) Implied Price: ${dcf_perp_res['Price']:.2f}\n")
        f.write(f"DCF – Exit Multiple (EBIT x {BASE_EXIT_MULTIPLE_EBIT:.1f}) Implied Price: ${dcf_mult_res['Price']:.2f}\n")
        # note if shares were assumed rather than obtained from SEC/market
        if dcf_perp_res.get("SharesAssumed") or dcf_mult_res.get("SharesAssumed"):
            f.write("\nNote: Shares outstanding were not available from SEC or market data.\n")
            f.write(f"A default shares assumption of {int(DEFAULT_ASSUMED_SHARES):,} was used to compute per-share prices.\n")
        if not math.isnan(price_legacy):
            f.write(f"Comps EV/Sales – Legacy OEM median → Price (rough): ${price_legacy:.2f}\n")
        if not math.isnan(price_ev):
            f.write(f"Comps EV/Sales – EV cohort median → Price (rough): ${price_ev:.2f}\n")
        f.write("\nKey driver paths used:\n")
        f.write(f"  Revenue growth path: {np.round(paths['g']*100,1)} %\n")
        f.write(f"  EBIT margin path:    {np.round(paths['ebit_margin']*100,1)} % of sales\n")
        f.write(f"  CapEx/Revenue path:  {np.round(paths['capex_rev']*100,1)} % of sales\n")
        f.write(f"  NWC/Revenue floor:   {paths['nwc_rev'][0]*100:.1f} % of sales\n")
        f.write("\nFiles produced in ./outputs (CSVs + PNG charts + this summary).\n")

    print("\nDone! Check the 'outputs/' folder for CSVs, charts, and summary.\n")

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    main()
