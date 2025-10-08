# streamlit_ajinkyas_top10.py
"""
Ajinkya's Stocks - Top 10 Sectors Top-5 picks (Interval-tuned)

UI title: "Ajinkya's Stocks"
"""

import streamlit as st
st.set_page_config(page_title="Ajinkya's Stocks", layout="centered")
st.markdown("<h1 style='text-align:center; color:#0b4f6c;'>Ajinkya's Stocks</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#374151;'>Top 5 stocks for each of the Top 10 sectors — tailored to your holding period. Beginner-friendly reasons.</p>", unsafe_allow_html=True)
st.markdown("---")

col1, col2, col3 = st.columns([3,1,1])
with col1:
    fmp_key = st.text_input("FMP API Key (optional)", type="password")
with col2:
    interval = st.selectbox("Holding period", ['Short Term (15d - 1 month)','Mid Term (3 - 6 months)','Long Term (1 year)'], index=0)
with col3:
    fast_mode = st.checkbox("Fast mode (1-year history)", value=True)

generate = st.button("Generate Top 10 Sectors (50 picks)")

import pandas as pd, numpy as np, yfinance as yf, requests, io, math, time, json, os
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ANALYZER = SentimentIntensityAnalyzer()
APP_ROOT = Path(__file__).parent
CACHE_DIR = APP_ROOT / "cache_ajinkya_top10"
PRICE_DIR = CACHE_DIR / "prices"
FMP_DIR = CACHE_DIR / "fmp"
PRICE_DIR.mkdir(parents=True, exist_ok=True)
FMP_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_DAYS_FAST = 365
HISTORY_DAYS_FULL = 365*3
BATCH_SIZE = 120
TOP_K_PER_SECTOR = 5
SECTOR_LIMIT = 10
MIN_PRICE_HISTORY = 90
PRICE_TTL_HOURS = 24
RESULTS_TTL_HOURS = 12
MAX_ENRICH = 300

@st.cache_data(ttl=24*3600)
def fetch_nifty_symbols():
    urls = ["https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
            "https://archives.nseindia.com/content/equities/EQUITY_L.csv"]
    headers={'User-Agent':'Mozilla/5.0'}
    syms=set()
    for u in urls:
        try:
            r = requests.get(u, headers=headers, timeout=10)
            if r.status_code==200 and r.text:
                try:
                    df = pd.read_csv(io.StringIO(r.text))
                    for col in ('Symbol','SYMBOL','symbol'):
                        if col in df.columns:
                            for s in df[col].dropna().astype(str):
                                syms.add(s.strip().upper())
                            break
                except Exception:
                    for line in r.text.splitlines()[1:]:
                        parts=line.split(',')
                        if parts and parts[0].strip(): syms.add(parts[0].strip().upper())
        except Exception:
            continue
    return sorted([s for s in syms if s.isalnum() and 2<=len(s)<=12])

@st.cache_data(ttl=12*3600)
def get_top300_universe():
    symbols = fetch_nifty_symbols()
    tickers = [s + ".NS" for s in symbols]
    meta = {}
    def worker(tk):
        try:
            info = yf.Ticker(tk).info
            return tk, info.get('marketCap',0)
        except Exception:
            return tk, 0
    for i in range(0, len(tickers), 100):
        batch = tickers[i:i+100]
        with ThreadPoolExecutor(max_workers=12) as ex:
            futures = {ex.submit(worker, tk): tk for tk in batch}
            for fut in as_completed(futures):
                try:
                    tk, mc = fut.result(); meta[tk]=mc
                except Exception:
                    continue
    ranked = sorted(meta.items(), key=lambda x: x[1] or 0, reverse=True)
    return [tk for tk, mc in ranked[:300]]

def price_path(tk): return PRICE_DIR / f"{tk.replace('/','_')}.parquet"
def price_fresh(tk, hours=PRICE_TTL_HOURS):
    p = price_path(tk)
    if not p.exists(): return False
    try: return (datetime.now() - datetime.fromtimestamp(p.stat().st_mtime)) < timedelta(hours=hours)
    except Exception: return False

@st.cache_data(ttl=24*3600)
def load_price(tk):
    p = price_path(tk)
    if not p.exists(): return None
    try:
        return pd.read_parquet(p)
    except Exception:
        try: return pd.read_csv(p.with_suffix('.csv'))
        except Exception: return None

def batch_download_missing(tickers, period_days=HISTORY_DAYS_FULL):
    end = datetime.now(); start = end - timedelta(days=period_days)
    missing = [t for t in tickers if not price_fresh(t)]
    if not missing: return 0
    for i in range(0, len(missing), BATCH_SIZE):
        chunk = missing[i:i+BATCH_SIZE]
        try:
            df_all = yf.download(chunk, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), group_by='ticker', progress=False)
        except Exception:
            df_all = pd.DataFrame()
        if len(chunk) == 1:
            tk = chunk[0]
            try:
                sub = df_all[['Open','High','Low','Close','Volume']].dropna()
                if not sub.empty: sub.to_parquet(price_path(tk))
            except Exception: pass
        else:
            for tk in chunk:
                try:
                    sub = df_all[tk][['Open','High','Low','Close','Volume']].dropna()
                    if not sub.empty: sub.to_parquet(price_path(tk))
                except Exception:
                    try:
                        single = yf.download(tk, start=start.strftime("%Y-%m-%d"), end=start.strftime("%Y-%m-%d"), progress=False)
                        if not single.empty:
                            sub = single[['Open','High','Low','Close','Volume']].dropna()
                            if not sub.empty: sub.to_parquet(price_path(tk))
                    except Exception: pass
    return len(missing)

@st.cache_data(ttl=24*3600)
def resolve_sector(tk, fmp_key=None):
    sym = tk.replace('.NS','').upper()
    if fmp_key:
        try:
            r = requests.get(f"https://financialmodelingprep.com/api/v3/profile/{sym}?apikey={fmp_key}", timeout=8)
            if r.status_code==200 and r.text:
                data = r.json()
                prof = data[0] if isinstance(data, list) and data else data if isinstance(data, dict) else None
                if prof:
                    for fld in ('sector','industry','industryCategory'):
                        v = prof.get(fld)
                        if v and isinstance(v, str) and v.strip():
                            return v.strip()
        except Exception:
            pass
    try:
        info = yf.Ticker(tk).info
        for fld in ('sector','industry'):
            v = info.get(fld)
            if v and isinstance(v, str) and v.strip():
                return v.strip()
    except Exception:
        pass
    try:
        url = f"https://www.nseindia.com/api/quote-equity?symbol={sym}"
        headers = {'User-Agent':'Mozilla/5.0','Accept':'application/json, text/javascript, */*; q=0.01'}
        r = requests.get(url, headers=headers, timeout=8)
        if r.status_code == 200 and r.text:
            data = r.json()
            com = data.get('companyProfile') or data.get('info')
            if isinstance(com, dict):
                for fld in ('industry','sector','industryType'):
                    v = com.get(fld)
                    if v and isinstance(v, str) and v.strip(): return v.strip()
    except Exception:
        pass
    try:
        tkobj = yf.Ticker(tk)
        summary = tkobj.info.get('longBusinessSummary','') if hasattr(tkobj, 'info') else ''
        if summary and isinstance(summary, str):
            keywords = {'bank':'Banking','finance':'Financial Services','pharma':'Pharmaceuticals','healthcare':'Healthcare','technology':'Information Technology','software':'Information Technology','cement':'Cement','oil':'Oil & Gas','power':'Power','auto':'Automobile','chemical':'Chemicals','steel':'Metals'}
            s = summary.lower()
            for k,v in keywords.items():
                if k in s:
                    return v
    except Exception:
        pass
    return "sector N/A"

@st.cache_data(ttl=24*3600)
def fmp_earnings_cached(sym, api_key):
    p = FMP_DIR / f"earnings_{sym}.json"
    if p.exists():
        try: return json.loads(p.read_text(encoding='utf-8'))
        except Exception: pass
    if not api_key: return {}
    try:
        r = requests.get(f"https://financialmodelingprep.com/api/v3/historical/earnings/{sym}?limit=8&apikey={api_key}", timeout=8)
        if r.status_code==200:
            data = r.json(); p.write_text(json.dumps(data), encoding='utf-8'); return data
    except Exception: pass
    return {}

def earnings_signals(earnings_json):
    if not earnings_json or not isinstance(earnings_json, list): return {}
    eps_list=[]; surprises=[]
    for rec in earnings_json:
        try:
            eps = rec.get('eps') or rec.get('reportedEPS') or None
            est = rec.get('estimatedEPS') or None
            if eps is not None: eps_list.append(float(eps))
            if est is not None and eps is not None:
                try: surprises.append((float(eps)-float(est))/abs(float(est)) if float(est)!=0 else 0.0)
                except Exception: pass
        except Exception: continue
    out={}
    if eps_list:
        out['eps_surprise_recent'] = float(surprises[0]) if surprises else 0.0
        try:
            y = np.array(eps_list[-6:]); x = np.arange(len(y))
            out['eps_trend'] = float(np.polyfit(x,y,1)[0]) if len(y)>1 else 0.0
        except Exception:
            out['eps_trend']=0.0
    return out

def quick_scan_metrics(universe, chosen_days):
    quick = []
    for tk in universe:
        df = load_price(tk)
        if df is None or 'Close' not in df.columns or len(df['Close'].dropna()) < MIN_PRICE_HISTORY:
            continue
        close = df['Close'].dropna()
        fwd = close.shift(-chosen_days)/close - 1; fwd = fwd.dropna()
        if fwd.empty: continue
        mean_fw = float(fwd.mean()); vol = float(close.pct_change().dropna().std()); avg_vol = float(df['Volume'].dropna().tail(90).mean()) if 'Volume' in df.columns else 0.0
        quick.append({'ticker':tk,'mean_fw':mean_fw,'vol':vol,'avg_vol':avg_vol})
    return quick

def quick_score(q, interval_label):
    score = q['mean_fw']*100 + (1.0/(1.0+q['vol']))*12 + math.log10(max(q['avg_vol'],1))*1.5
    if interval_label == 'Short Term (15d - 1 month)': score += q['mean_fw']*100
    return score

def full_score(item, interval_label):
    m=item['metrics']; meta=item['meta']; earnings=item.get('earnings',{}); news=item.get('news',{}); health=item.get('health',{})
    mean_fw=m.get('mean_fw',0); vol=m.get('vol',0); avg_vol=m.get('avg_vol',0); max_dd=m.get('max_dd',1)
    mc=meta.get('marketCap') or 0; pe=meta.get('pe') or None
    eps_surprise = earnings.get('eps_surprise_recent',0.0) if earnings else 0.0
    score=0.0
    if interval_label=='Short Term (15d - 1 month)':
        score += mean_fw*240 + (1.0/(1.0+vol))*50 + math.log10(max(avg_vol,1))*6
        score += max(0.0, eps_surprise)*300
        if avg_vol > 50000: score += 20
    elif interval_label=='Mid Term (3 - 6 months)':
        score += mean_fw*140 + (1.0/(1.0+vol))*70 + math.log10(mc+1)*6
        score += (earnings.get('eps_trend',0.0) or 0.0)*120 + (earnings.get('rev_trend',0.0) or 0.0)*80
    else:
        score += (1.0/(1.0+vol))*120 + (1.0/(1.0+max_dd))*120 + math.log10(mc+1)*12
        score += (earnings.get('eps_trend',0.0) or 0.0)*200 + (earnings.get('rev_trend',0.0) or 0.0)*120
        if health.get('healthy'): score += 50
    if mc < 5e9: score *= 0.7
    if avg_vol < 15000: score *= 0.8
    return float(score)

def beginner_explanation(tk, item, interval_label):
    m=item['metrics']; meta=item['meta']; earnings=item.get('earnings',{}); news=item.get('news',{}); health=item.get('health',{})
    sector = meta.get('sector','sector N/A')
    lines = []
    try:
        info = yf.Ticker(tk).info
        cname = info.get('shortName') or info.get('longName') or tk
    except Exception:
        cname = tk
    lines.append(f"{cname} ({tk}) — Sector: {sector}.")
    if interval_label=='Short Term (15d - 1 month)':
        lines.append("Why short-term: recent price movement and nearby company updates suggest it may rise over the next few weeks.")
        if earnings.get('eps_surprise_recent',0):
            lines.append(f"It recently beat earnings by {(earnings.get('eps_surprise_recent')*100):.1f}%, which often pushes price up quickly.")
        if news.get('contract'):
            lines.append("Recent company news includes deals/contracts supporting quick growth.")
        lines.append("Good for short-term because the stock trades in high volume and you can buy/sell quickly.")
    elif interval_label=='Mid Term (3 - 6 months)':
        lines.append("Why mid-term: the business is showing steady improvement and the stock has moderate swings — suitable for holding a few months.")
        if earnings.get('eps_trend',0):
            lines.append("Earnings are trending upward, supporting growth over the mid-term.")
        lines.append("This choice balances growth with lower chance of sudden drops compared to smaller companies.")
    else:
        lines.append("Why long-term: the company looks financially steady and likely to grow over a year.")
        if health.get('healthy'):
            lines.append("Financial checks (debt, profit) appear healthy, which lowers long-term risk.")
        lines.append("Good for long-term because of stable earnings and lower daily price swings.")
    facts = []
    mc = meta.get('marketCap') or 0
    if mc:
        facts.append(f"Size: ~₹{mc/1e9:.1f}B")
    avg_vol = m.get('avg_vol',0)
    if avg_vol:
        facts.append(f"Avg daily shares traded: {int(avg_vol)}")
    vol = m.get('vol',0)
    facts.append(f"Typical daily price move: {(vol*100):.2f}%")
    if news.get('titles'):
        facts.append("Recent headlines: " + ("; ".join(news.get('titles')[:2])))
    if earnings.get('eps_surprise_recent',0):
        facts.append(f"Recent EPS surprise: {(earnings.get('eps_surprise_recent')*100):.1f}%")
    if facts:
        lines.append("Key facts: " + " | ".join(facts))
    lines.append("Risk note: No investment is risk-free. Use small stop-loss (e.g., 5-8%) and check company news before buying.")
    return " ".join(lines)

def cache_key(fmp_key, interval_label, fast_mode_flag):
    return (fmp_key.strip()[:24] if fmp_key else "nofmp") + "__" + interval_label.replace(" ","_") + ("__fast" if fast_mode_flag else "__full")

def results_path(key):
    return CACHE_DIR / f"results_{key}.json"

def save_results(key, data):
    try:
        results_path(key).write_text(json.dumps({'ts': datetime.now().isoformat(), 'data': data}), encoding='utf-8')
    except Exception:
        pass

def load_results(key):
    p = results_path(key)
    if not p.exists(): return None
    try:
        j = json.loads(p.read_text(encoding='utf-8'))
        ts = datetime.fromisoformat(j.get('ts'))
        if (datetime.now() - ts) < timedelta(hours=RESULTS_TTL_HOURS):
            return j.get('data')
    except Exception:
        return None
    return None

if generate:
    st.info("Generating Top 10 sectors × Top 5 picks (up to 50 stocks).")
    key = cache_key(fmp_key or "", interval, fast_mode)
    cached = load_results(key)
    if cached:
        st.success("Loaded cached results.")
        for sector_name, entries in cached.items():
            st.markdown(f"### {sector_name} — Top {len(entries)}")
            for i, it in enumerate(entries, start=1):
                st.markdown(f"**{i}. {it['ticker']}**  \n{it['explanation']}")
                st.markdown("---")
        st.caption("Cached results (valid for 12 hours).")
        st.stop()

    universe = get_top300_universe()
    st.write(f"Universe size: {len(universe)} (Top NIFTY300)")
    history_days = HISTORY_DAYS_FAST if fast_mode else HISTORY_DAYS_FULL
    missing = [t for t in universe if not price_fresh(t)]
    if missing:
        with st.spinner(f"Downloading price data for {len(missing)} tickers..."):
            batch_download_missing(universe, period_days=history_days)

    # interval mapping
    if interval == 'Short Term (15d - 1 month)':
        days_list = [15, 30]; chosen_days = 30
    elif interval == 'Mid Term (3 - 6 months)':
        days_list = [90, 180]; chosen_days = 180
    else:
        days_list = [365]; chosen_days = 365

    quick = quick_scan_metrics(universe, chosen_days)
    if not quick:
        st.error("No tickers had sufficient price history.")
        st.stop()
    for q in quick:
        q['qscore'] = quick_score(q, interval)
    quick_sorted = sorted(quick, key=lambda x: x['qscore'], reverse=True)
    candidate_count = min(MAX_ENRICH, max(200, int(len(quick_sorted)*0.8)))
    candidates = [q['ticker'] for q in quick_sorted[:candidate_count]]
    st.write(f"Candidates selected for deep enrichment: {len(candidates)}")

    meta_map = {}
    with ThreadPoolExecutor(max_workers=24) as ex:
        futures = {ex.submit(lambda t: (t, yf.Ticker(t).info), tk): tk for tk in candidates}
        for fut in as_completed(futures):
            try:
                tk, info = fut.result(); meta_map[tk] = {'marketCap': info.get('marketCap',0), 'pe': info.get('trailingPE') or info.get('forwardPE') or None}
            except Exception:
                continue

    news_map = {}
    if fmp_key and candidates:
        try:
            base = "https://financialmodelingprep.com/api/v3/stock_news"
            for i in range(0, len(candidates), 20):
                batch = candidates[i:i+20]; q = ",".join([b.replace('.NS','') for b in batch])
                r = requests.get(f"{base}?tickers={q}&limit=50&apikey={fmp_key}", timeout=10)
                if r.status_code==200:
                    data = r.json()
                    for item in data:
                        sym = item.get('symbol'); title = item.get('title') or item.get('text') or ""
                        if sym:
                            tk = sym if sym.endswith('.NS') else sym + '.NS'
                            news_map.setdefault(tk, []).append(title)
        except Exception:
            news_map = {}

    enriched = []
    for tk in candidates:
        df = load_price(tk)
        if df is None or 'Close' not in df.columns or len(df['Close'].dropna()) < MIN_PRICE_HISTORY: continue
        close = df['Close'].dropna()
        fwd_values = []
        for d in days_list:
            fwd = close.shift(-d)/close - 1; fwd = fwd.dropna()
            if not fwd.empty:
                fwd_values.append(float(fwd.mean()))
        if not fwd_values: continue
        mean_fw = float(np.mean(fwd_values))
        daily = close.pct_change().dropna()
        vol = float(daily.std())
        roll_max = close.cummax(); max_dd = float(((roll_max - close)/roll_max).max())
        avg_vol = float(df['Volume'].dropna().tail(90).mean()) if 'Volume' in df.columns else 0.0
        meta = meta_map.get(tk, {})
        mc = meta.get('marketCap') or 0; pe = meta.get('pe') or None
        sector = resolve_sector(tk, fmp_key if fmp_key else None)
        earnings = {}
        health = {}
        if fmp_key:
            sym = tk.replace('.NS','')
            ej = fmp_earnings_cached(sym, fmp_key)
            earnings = earnings_signals(ej) if isinstance(ej, list) else {}
            try:
                r = requests.get(f"https://financialmodelingprep.com/api/v3/ratios/{sym}?limit=1&apikey={fmp_key}", timeout=8)
                if r.status_code==200:
                    data = r.json()
                    if isinstance(data, list) and data:
                        r0 = data[0]
                        de = r0.get('debtEquity') or r0.get('debtToEquity')
                        pm = r0.get('netProfitMargin') or r0.get('profitMargin')
                        roe = r0.get('returnOnEquity') or r0.get('roe')
                        healthy=False
                        try:
                            if de is not None and float(de) < 3 and pm is not None and float(pm) > 0 and roe is not None and float(roe) > 0:
                                healthy=True
                        except: healthy=False
                        health={'healthy':healthy}
            except Exception:
                health={}
        news_items = news_map.get(tk, [])
        news = {'contract': any('contract' in s.lower() or 'deal' in s.lower() or 'mou' in s.lower() or 'signed' in s.lower() for s in news_items), 'titles': news_items}
        item = {'ticker': tk, 'metrics': {'mean_fw': mean_fw, 'vol': vol, 'avg_vol': avg_vol, 'max_dd': max_dd}, 'meta': {'marketCap': mc, 'pe': pe, 'sector': sector}, 'earnings': earnings, 'news': news, 'health': health}
        item['score'] = full_score(item, interval)
        enriched.append(item)

    if not enriched:
        st.error("No enriched candidates found. Try prewarm or provide FMP key.")
        st.stop()

    df_en = pd.DataFrame([{'ticker':e['ticker'], 'sector': e['meta'].get('sector','sector N/A'), 'score': e['score']} for e in enriched])
    df_valid = df_en[df_en['sector'].str.lower() != 'sector n/a']
    if not df_valid.empty:
        sector_counts = df_valid['sector'].value_counts().head(SECTOR_LIMIT)
    else:
        sector_counts = df_en['sector'].value_counts().head(SECTOR_LIMIT)
    top_sectors = sector_counts.index.tolist()
    if len(top_sectors) < SECTOR_LIMIT:
        extra = [s for s in df_en['sector'].value_counts().index.tolist() if s not in top_sectors]
        for s in extra:
            top_sectors.append(s)
            if len(top_sectors) >= SECTOR_LIMIT: break

    final = {}
    total_selected = 0
    for sector in top_sectors:
        items = [e for e in enriched if e['meta'].get('sector','sector N/A') == sector]
        top5 = sorted(items, key=lambda x: x['score'], reverse=True)[:TOP_K_PER_SECTOR]
        entries = []
        for it in top5:
            expl = beginner_explanation(it['ticker'], it, interval)
            entries.append({'ticker': it['ticker'], 'explanation': expl, 'score': it['score']})
            total_selected += 1
        final[sector] = entries

    st.success(f"Top {len(top_sectors)} sectors selected. Total stocks shown: {total_selected} (up to {TOP_K_PER_SECTOR} per sector).")
    for sector in top_sectors:
        if sector.lower() == 'sector n/a': continue
        entries = final.get(sector, [])
        if not entries: continue
        st.markdown(f"### {sector} — Top {len(entries)} Picks")
        for i, it in enumerate(entries, start=1):
            st.markdown(f"**{i}. {it['ticker']}**  \n{it['explanation']}")
            st.markdown("---")

    if 'sector N/A' in final and final['sector N/A']:
        st.warning("Some tickers could not be reliably mapped to a sector. They are shown below for completeness.")
        st.markdown("### sector N/A — Top picks (unclassified)")
        for i, it in enumerate(final['sector N/A'], start=1):
            st.markdown(f"**{i}. {it['ticker']}**  \n{it['explanation']}")
            st.markdown("---")

    save_results(key, final)
    st.caption("Results cached for 12 hours. Provide FMP key for improved sector mapping and news/earnings enrichment.")
