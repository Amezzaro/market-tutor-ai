import math
import random
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="Market Tutor AI V6", page_icon="🎓", layout="wide")

APP_DIR = Path(__file__).resolve().parent
DIARY_FILE = APP_DIR / "market_tutor_diary.csv"

DEFAULT_WATCHLIST = ["RKLB", "CCJ", "PLTR", "OKLO", "SOUN", "SYM", "KTOS", "CRSP", "AMD", "VST"]

@st.cache_data(ttl=60 * 30)
def fetch_yahoo(symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"range": period, "interval": interval}
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, params=params, headers=headers, timeout=30)
    r.raise_for_status()
    result = r.json()["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    df = pd.DataFrame({
        "time": pd.to_datetime(result["timestamp"], unit="s"),
        "open": quote["open"],
        "high": quote["high"],
        "low": quote["low"],
        "close": quote["close"],
        "volume": quote["volume"],
    }).dropna()
    return add_indicators(df)

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["vol20"] = df["volume"].rolling(20).mean()
    df["body"] = (df["close"] - df["open"]).abs()
    df["range"] = df["high"] - df["low"]
    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
    df["is_green"] = df["close"] > df["open"]
    df["is_red"] = df["close"] < df["open"]
    df["high60"] = df["high"].rolling(60).max()
    df["low60"] = df["low"].rolling(60).min()
    return df

def support_resistance(df: pd.DataFrame, lookback: int = 60):
    recent = df.tail(lookback)
    return float(recent["low"].min()), float(recent["high"].max())

def candle_type(row) -> str:
    body = float(row["body"])
    rng = float(row["range"])
    if rng <= 0:
        return "candela neutra"
    lower = float(row["lower_wick"])
    upper = float(row["upper_wick"])
    if body / rng < 0.15:
        return "doji / indecisione"
    if lower > body * 2 and upper < body * 1.2:
        return "martello potenziale"
    if upper > body * 2 and lower < body * 1.2:
        return "rifiuto / shooting star potenziale"
    if row["is_green"] and body / rng > 0.55:
        return "candela verde decisa"
    if row["is_red"] and body / rng > 0.55:
        return "candela rossa decisa"
    return "candela normale"

def detect_patterns(symbol: str, df: pd.DataFrame):
    patterns = []
    if len(df) < 60:
        return patterns
    support, resistance = support_resistance(df)
    for _, row in df.tail(90).iterrows():
        if pd.isna(row["vol20"]) or row["range"] <= 0:
            continue
        price = float(row["close"])
        ctype = candle_type(row)
        vol_ratio = float(row["volume"] / row["vol20"]) if row["vol20"] else 0
        near_support = abs(price - support) / support < 0.05
        near_resistance = abs(price - resistance) / resistance < 0.05
        if "martello" in ctype and near_support:
            patterns.append({"Ticker": symbol, "Data": row["time"].strftime("%Y-%m-%d"), "Pattern": "Martello su supporto", "Forza": 8, "Spiegazione": "Ombra inferiore lunga vicino a un supporto: i venditori hanno spinto giù, ma i compratori hanno reagito."})
        if "rifiuto" in ctype and near_resistance:
            patterns.append({"Ticker": symbol, "Data": row["time"].strftime("%Y-%m-%d"), "Pattern": "Rifiuto su resistenza", "Forza": 8, "Spiegazione": "Ombra superiore lunga vicino a resistenza: i compratori hanno provato a salire, ma i venditori hanno respinto."})
        if "verde decisa" in ctype and vol_ratio > 1.5:
            patterns.append({"Ticker": symbol, "Data": row["time"].strftime("%Y-%m-%d"), "Pattern": "Candela verde forte + volume", "Forza": 7, "Spiegazione": "Corpo verde ampio e volume sopra media: compratori presenti in modo più credibile."})
        if "rossa decisa" in ctype and vol_ratio > 1.5:
            patterns.append({"Ticker": symbol, "Data": row["time"].strftime("%Y-%m-%d"), "Pattern": "Candela rossa forte + volume", "Forza": 7, "Spiegazione": "Corpo rosso ampio e volume sopra media: pressione di vendita significativa."})
    return patterns[-20:]

def support_reaction_text(price, support, resistance, ctype, vol_ratio, near_support, near_resistance):
    if near_support:
        if "martello" in ctype or ("verde" in ctype and vol_ratio >= 1.2):
            return "Il prezzo è vicino al supporto e mostra una prima reazione interessante. Non è una certezza, ma è una situazione didatticamente rilevante."
        if "rossa" in ctype:
            return "Il prezzo è vicino al supporto, ma l'ultima candela è debole. Qui serve conferma prima di parlare di reazione positiva."
        return "Il prezzo è vicino al supporto. La domanda giusta è: i compratori stanno davvero reagendo o il supporto sta per cedere?"
    if near_resistance:
        if "rifiuto" in ctype:
            return "Il prezzo è vicino alla resistenza e mostra un rifiuto. I venditori sembrano presenti in area alta."
        return "Il prezzo è vicino alla resistenza. Qui bisogna osservare se rompe con volume o viene respinto."
    return "Il prezzo non è in una zona tecnica estrema. In questo caso conta soprattutto il trend e la qualità delle candele."

def build_lesson(symbol, price, support, resistance, vol_ratio, ctype, notes, reaction, parts, score):
    lines = [
        f"**{symbol}** ha uno score didattico di **{score}/10**.",
        "",
        f"Prezzo: **{price:.2f}**. Supporto recente: **{support:.2f}**. Resistenza recente: **{resistance:.2f}**.",
        f"Ultima candela: **{ctype}**. Volume: **{vol_ratio:.2f}x** la media a 20 periodi.",
        "",
        "### Punteggio",
    ]
    for k, v in parts.items():
        lines.append(f"- {k}: **{v}**")
    lines += ["", "### Reazione al supporto / resistenza", reaction, "", "### Indizi"]
    for n in notes[:5]:
        lines.append(f"- {n}")
    lines += ["", "### Domanda didattica", "Se domani comparisse una candela verde ampia con volume sopra la media, la tua lettura diventerebbe più costruttiva o resteresti prudente?"]
    return "\n".join(lines)

def analyze_symbol(symbol: str, df: pd.DataFrame) -> dict:
    if len(df) < 60:
        return {"ticker": symbol, "score": 0, "status": "Dati insufficienti", "lesson": "Non ci sono abbastanza dati."}
    last = df.iloc[-1]
    prev = df.iloc[-2]
    support, resistance = support_resistance(df)
    price = float(last["close"])
    vol_ratio = float(last["volume"] / last["vol20"]) if last["vol20"] and not math.isnan(last["vol20"]) else 0
    ctype = candle_type(last)
    near_support = abs(price - support) / support < 0.05
    near_resistance = abs(price - resistance) / resistance < 0.05
    parts = {}
    notes = []
    if last["ma20"] > last["ma50"] and price > last["ma20"]:
        parts["Trend"] = 3; notes.append("Trend costruttivo: prezzo sopra MA20 e MA20 sopra MA50.")
    elif last["ma20"] > last["ma50"]:
        parts["Trend"] = 2; notes.append("Trend medio positivo, ma prezzo sotto MA20: possibile correzione nel trend.")
    elif last["ma20"] < last["ma50"] and price < last["ma20"]:
        parts["Trend"] = 0; notes.append("Trend debole: prezzo sotto MA20 e MA20 sotto MA50.")
    else:
        parts["Trend"] = 1; notes.append("Trend misto: fase laterale o di transizione.")
    if near_support:
        parts["Supporto"] = 2; notes.append(f"Prezzo vicino al supporto recente in area {support:.2f}.")
    elif near_resistance:
        parts["Supporto"] = 1; notes.append(f"Prezzo vicino alla resistenza recente in area {resistance:.2f}.")
    else:
        parts["Supporto"] = 0
    if vol_ratio >= 1.5:
        parts["Volume"] = 2; notes.append(f"Volume elevato: {vol_ratio:.2f}x la media a 20 periodi.")
    elif vol_ratio >= 1.0:
        parts["Volume"] = 1; notes.append(f"Volume nella media o leggermente sopra: {vol_ratio:.2f}x.")
    else:
        parts["Volume"] = 0; notes.append(f"Volume basso: {vol_ratio:.2f}x. Movimento meno convincente.")
    if "martello" in ctype and near_support:
        parts["Candela"] = 2; notes.append("Possibile martello vicino a supporto: reazione dei compratori da studiare.")
    elif "verde decisa" in ctype:
        parts["Candela"] = 2; notes.append("Candela verde decisa: compratori presenti nella seduta.")
    elif "rossa decisa" in ctype:
        parts["Candela"] = 1; notes.append("Candela rossa decisa: venditori aggressivi, situazione utile da studiare.")
    elif "rifiuto" in ctype and near_resistance:
        parts["Candela"] = 1; notes.append("Rifiuto vicino a resistenza: venditori presenti in area alta.")
    else:
        parts["Candela"] = 0; notes.append(f"Ultima candela: {ctype}.")
    breakout = price > float(prev["high60"]) and vol_ratio > 1.2
    breakdown = price < float(prev["low60"]) and vol_ratio > 1.2
    if breakout:
        parts["Momentum"] = 1; notes.append("Breakout: prezzo sopra la resistenza recente con volume.")
    elif breakdown:
        parts["Momentum"] = 1; notes.append("Breakdown: prezzo sotto il supporto recente con volume.")
    else:
        parts["Momentum"] = 0
    score = sum(parts.values())
    status = "Molto interessante" if score >= 8 else "Interessante" if score >= 6 else "Da osservare" if score >= 4 else "Poco chiaro"
    reaction = support_reaction_text(price, support, resistance, ctype, vol_ratio, near_support, near_resistance)
    lesson = build_lesson(symbol, price, support, resistance, vol_ratio, ctype, notes, reaction, parts, score)
    return {"ticker": symbol, "score": score, "status": status, "price": price, "support": support, "resistance": resistance, "volume_ratio": vol_ratio, "candle_type": ctype, "parts": parts, "notes": notes, "reaction": reaction, "lesson": lesson}

def make_chart(df: pd.DataFrame, symbol: str):
    support, resistance = support_resistance(df)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=symbol))
    fig.add_trace(go.Scatter(x=df["time"], y=df["ma20"], name="MA20", mode="lines"))
    fig.add_trace(go.Scatter(x=df["time"], y=df["ma50"], name="MA50", mode="lines"))
    fig.add_hline(y=support, line_dash="dot", annotation_text=f"Supporto 60: {support:.2f}")
    fig.add_hline(y=resistance, line_dash="dot", annotation_text=f"Resistenza 60: {resistance:.2f}")
    fig.update_layout(height=650, title=f"{symbol} - Market Tutor AI V6", xaxis_rangeslider_visible=False, yaxis_title="Prezzo")
    return fig

def make_volume_chart(df: pd.DataFrame, symbol: str):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["time"], y=df["volume"], name="Volume"))
    fig.add_trace(go.Scatter(x=df["time"], y=df["vol20"], name="Volume medio 20", mode="lines"))
    fig.update_layout(height=260, title=f"{symbol} - Volume", yaxis_title="Volume")
    return fig

def save_lesson(a):
    entry = {"timestamp": datetime.now().isoformat(timespec="seconds"), "ticker": a.get("ticker"), "score": a.get("score"), "status": a.get("status"), "price": a.get("price"), "support": a.get("support"), "resistance": a.get("resistance"), "volume_ratio": a.get("volume_ratio"), "candle_type": a.get("candle_type"), "reaction": a.get("reaction")}
    df = pd.DataFrame([entry])
    if DIARY_FILE.exists(): df.to_csv(DIARY_FILE, mode="a", index=False, header=False)
    else: df.to_csv(DIARY_FILE, index=False)

def load_diary():
    return pd.read_csv(DIARY_FILE) if DIARY_FILE.exists() else pd.DataFrame()

def training_setup(data):
    candidates = [k for k, v in data.items() if len(v) > 120]
    if not candidates: return None, None
    symbol = random.choice(candidates)
    df = data[symbol]
    cut = random.randint(70, len(df) - 30)
    return symbol, cut

def training_chart(df, cut, reveal=False):
    show = df.iloc[:cut + 30] if reveal else df.iloc[:cut]
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=show["time"], open=show["open"], high=show["high"], low=show["low"], close=show["close"], name="Training"))
    fig.add_vline(x=df.iloc[cut]["time"], line_dash="dot", annotation_text="Decisione")
    fig.update_layout(height=600, title="Allenamento Trader - seguito rivelato" if reveal else "Allenamento Trader - grafico senza futuro", xaxis_rangeslider_visible=False)
    return fig

QUIZ = [
    {"question":"Una candela con corpo piccolo e ombra inferiore molto lunga vicino a un supporto può indicare...", "options":["Possibile reazione dei compratori", "Volume nullo", "Breakout automatico"], "answer":"Possibile reazione dei compratori", "explanation":"L'ombra inferiore lunga indica che i venditori hanno spinto giù, ma i compratori hanno riportato il prezzo più in alto."},
    {"question":"Perché il volume è importante?", "options":["Perché misura il numero di scambi", "Perché indica il prezzo massimo", "Perché sostituisce lo stop loss"], "answer":"Perché misura il numero di scambi", "explanation":"Il volume misura quante azioni sono state scambiate. Un movimento con volume alto è più credibile."},
    {"question":"Qual è la frase più corretta?", "options":["Non comprare il supporto, studia la reazione al supporto", "Compra sempre il supporto", "Compra sempre dopo una candela rossa"], "answer":"Non comprare il supporto, studia la reazione al supporto", "explanation":"Un supporto può rompersi. La reazione successiva è più informativa."},
]

st.title("🎓 Market Tutor AI V6")
st.caption("Tutor didattico per leggere grafici. Non dà segnali buy/sell: insegna trend, supporti, resistenze, candele e volume.")

with st.sidebar:
    st.header("Impostazioni")
    symbols_text = st.text_area("Watchlist", "\n".join(DEFAULT_WATCHLIST), height=180)
    period = st.selectbox("Periodo", ["6mo", "1y", "2y", "5y"], index=1)
    interval = st.selectbox("Timeframe", ["1d", "1wk"], index=0)
    if st.button("Aggiorna dati"):
        st.cache_data.clear()

symbols = [s.strip().upper() for s in symbols_text.splitlines() if s.strip()]
tabs = st.tabs(["🏆 Classifica", "🎓 Lezione del giorno", "📈 Grafico tutor", "🔍 Pattern interessanti", "🧠 Quiz", "🎮 Allenamento Trader", "📖 Diario"])

data = {}; analysis = []; all_patterns = []
for sym in symbols:
    try:
        df = fetch_yahoo(sym, period, interval); data[sym] = df
        a = analyze_symbol(sym, df); analysis.append(a); all_patterns.extend(detect_patterns(sym, df))
    except Exception as e:
        analysis.append({"ticker": sym, "score": 0, "status": "Errore dati", "lesson": str(e), "notes": [str(e)]})
analysis = sorted(analysis, key=lambda x: x.get("score", 0), reverse=True)

with tabs[0]:
    st.subheader("Classifica didattica della watchlist")
    rows = []
    for a in analysis:
        parts = a.get("parts", {})
        rows.append({"Ticker": a["ticker"], "Score": a.get("score", 0), "Lettura": a.get("status", ""), "Trend": parts.get("Trend"), "Supporto": parts.get("Supporto"), "Volume": parts.get("Volume"), "Candela": parts.get("Candela"), "Momentum": parts.get("Momentum"), "Prezzo": round(a.get("price", 0), 2) if a.get("price") else None, "Candela tipo": a.get("candle_type", "")})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.info("Score alto = grafico interessante da studiare. Non significa comprare.")

with tabs[1]:
    st.subheader("🎓 Lezione del giorno")
    if analysis:
        best = analysis[0]
        st.markdown(f"## {best['ticker']} — {best.get('status', '')}")
        st.metric("Score didattico", f"{best.get('score', 0)}/10")
        st.markdown(best.get("lesson", ""))
        if st.button("Salva questa lezione nel diario"):
            save_lesson(best); st.success("Lezione salvata.")

with tabs[2]:
    st.subheader("📈 Grafico tutor")
    selected = st.selectbox("Scegli ticker", [a["ticker"] for a in analysis], key="chart_select")
    if selected in data:
        df = data[selected]; a = next(x for x in analysis if x["ticker"] == selected)
        st.plotly_chart(make_chart(df, selected), use_container_width=True)
        st.plotly_chart(make_volume_chart(df, selected), use_container_width=True)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Prezzo", f"{a.get('price', 0):.2f}"); c2.metric("Supporto", f"{a.get('support', 0):.2f}"); c3.metric("Resistenza", f"{a.get('resistance', 0):.2f}"); c4.metric("Volume/media", f"{a.get('volume_ratio', 0):.2f}x")
        st.markdown("### Reazione"); st.write(a.get("reaction", ""))
        st.markdown("### Note")
        for n in a.get("notes", []): st.write("• " + n)

with tabs[3]:
    st.subheader("🔍 Pattern interessanti rilevati")
    if all_patterns:
        st.dataframe(pd.DataFrame(all_patterns).sort_values(["Forza", "Data"], ascending=[False, False]), use_container_width=True, hide_index=True)
    else: st.info("Nessun pattern forte rilevato nella watchlist.")

with tabs[4]:
    st.subheader("🧠 Quiz")
    if "quiz_idx" not in st.session_state: st.session_state.quiz_idx = random.randint(0, len(QUIZ)-1)
    q = QUIZ[st.session_state.quiz_idx]; st.write(q["question"])
    ans = st.radio("Risposta", q["options"], key="quiz_answer_v6")
    if st.button("Controlla"):
        if ans == q["answer"]: st.success("Corretto.")
        else: st.error(f"Risposta corretta: {q['answer']}")
        st.info(q["explanation"])
    if st.button("Nuova domanda"):
        st.session_state.quiz_idx = random.randint(0, len(QUIZ)-1); st.rerun()

with tabs[5]:
    st.subheader("🎮 Allenamento Trader")
    st.write("L'app ti mostra un grafico tagliato: prova a leggere il contesto senza conoscere il futuro.")
    if "training_symbol" not in st.session_state or st.button("Nuovo esercizio"):
        sym, cut = training_setup(data); st.session_state.training_symbol = sym; st.session_state.training_cut = cut; st.session_state.training_reveal = False
    sym = st.session_state.get("training_symbol"); cut = st.session_state.get("training_cut")
    if sym and cut:
        df = data[sym]; st.write(f"Ticker di studio: **{sym}**")
        st.plotly_chart(training_chart(df, cut, reveal=st.session_state.get("training_reveal", False)), use_container_width=True)
        st.radio("La tua lettura prima di vedere il seguito:", ["Rialzista", "Laterale", "Ribassista", "Troppo poco chiaro"], key="training_choice")
        if st.button("Mostra il seguito"):
            st.session_state.training_reveal = True; st.rerun()
        if st.session_state.get("training_reveal", False):
            before = float(df.iloc[cut]["close"]); after = float(df.iloc[min(cut+30, len(df)-1)]["close"]); change = (after/before - 1) * 100
            st.metric("Movimento nei 30 periodi successivi", f"{change:.2f}%")
            st.info("Obiettivo: non indovinare sempre. Allenare l'occhio a trend, supporti, resistenze e volume.")
    else: st.warning("Non ci sono abbastanza dati per l'allenamento.")

with tabs[6]:
    st.subheader("📖 Diario")
    diary = load_diary()
    if diary.empty: st.write("Diario vuoto. Salva una lezione dalla tab 'Lezione del giorno'.")
    else:
        st.dataframe(diary.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
        st.download_button("Scarica diario CSV", diary.to_csv(index=False).encode("utf-8"), "market_tutor_diary.csv", "text/csv")
