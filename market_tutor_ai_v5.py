import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


st.set_page_config(
    page_title="Market Tutor AI V5",
    page_icon="🎓",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
DIARY_FILE = APP_DIR / "market_tutor_diary.csv"

DEFAULT_WATCHLIST = [
    "RKLB",
    "CCJ.TO",
    "PLTR",
    "OKLO",
    "SOUN",
    "SYM",
    "KTOS",
    "CRSP",
    "AMD",
    "VST",
]


# ----------------------------
# DATA
# ----------------------------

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
    df["pct_from_high60"] = (df["close"] / df["high60"] - 1) * 100
    df["pct_from_low60"] = (df["close"] / df["low60"] - 1) * 100

    return df


# ----------------------------
# ANALYSIS
# ----------------------------

def support_resistance(df: pd.DataFrame, lookback: int = 60):
    recent = df.tail(lookback)
    return float(recent["low"].min()), float(recent["high"].max())


def candle_type(row) -> str:
    body = float(row["body"])
    rng = float(row["range"])
    if rng == 0:
        return "candela neutra"

    lower = float(row["lower_wick"])
    upper = float(row["upper_wick"])

    if body / rng < 0.15:
        return "doji / indecisione"

    if lower > body * 2 and upper < body * 1.2:
        return "martello potenziale"

    if upper > body * 2 and lower < body * 1.2:
        return "rifiuto / shooting star potenziale"

    if row["is_green"] and body / rng > 0.6:
        return "candela verde decisa"

    if row["is_red"] and body / rng > 0.6:
        return "candela rossa decisa"

    return "candela normale"


def analyze_symbol(symbol: str, df: pd.DataFrame) -> dict:
    if len(df) < 60:
        return {
            "ticker": symbol,
            "score": 0,
            "status": "Dati insufficienti",
            "lesson": "Non ci sono abbastanza dati per una lettura didattica.",
        }

    last = df.iloc[-1]
    prev = df.iloc[-2]
    recent = df.tail(60)
    support, resistance = support_resistance(df)

    price = float(last["close"])
    vol_ratio = float(last["volume"] / last["vol20"]) if last["vol20"] and not math.isnan(last["vol20"]) else 0

    near_support = abs(price - support) / support < 0.05
    near_resistance = abs(price - resistance) / resistance < 0.05

    bullish_trend = last["ma20"] > last["ma50"] and price > last["ma20"]
    bearish_trend = last["ma20"] < last["ma50"] and price < last["ma20"]

    ctype = candle_type(last)
    score = 0
    reasons = []

    if bullish_trend:
        score += 3
        reasons.append("Trend rialzista: prezzo sopra MA20 e MA20 sopra MA50.")
    elif bearish_trend:
        score -= 1
        reasons.append("Trend ribassista: prezzo sotto MA20 e MA20 sotto MA50.")
    else:
        score += 1
        reasons.append("Trend misto/laterale: fase da interpretare con prudenza.")

    if near_support:
        score += 2
        reasons.append(f"Prezzo vicino al supporto recente circa {support:.2f}.")
    if near_resistance:
        score += 1
        reasons.append(f"Prezzo vicino alla resistenza recente circa {resistance:.2f}.")

    if vol_ratio > 1.5:
        score += 2
        reasons.append(f"Volume elevato: {vol_ratio:.2f}x la media a 20 periodi.")
    elif vol_ratio < 0.6:
        reasons.append("Volume basso: movimento meno convincente.")

    if "martello" in ctype and near_support:
        score += 3
        reasons.append("Possibile martello vicino a supporto: reazione dei compratori da studiare.")
    elif "verde decisa" in ctype and vol_ratio > 1.2:
        score += 2
        reasons.append("Candela verde decisa con volume: compratori presenti.")
    elif "rossa decisa" in ctype and vol_ratio > 1.2:
        score += 2
        reasons.append("Candela rossa decisa con volume: venditori aggressivi, utile da studiare.")
    elif "rifiuto" in ctype and near_resistance:
        score += 2
        reasons.append("Ombra superiore lunga vicino a resistenza: rifiuto del prezzo.")

    breakout = price > float(prev["high60"]) and vol_ratio > 1.3
    breakdown = price < float(prev["low60"]) and vol_ratio > 1.3

    if breakout:
        score += 3
        reasons.append("Breakout: chiusura sopra la resistenza recente con volume.")
    if breakdown:
        score += 3
        reasons.append("Breakdown: rottura sotto supporto recente con volume.")

    score = max(0, min(10, score))

    if score >= 8:
        status = "Molto interessante da studiare"
    elif score >= 6:
        status = "Interessante"
    elif score >= 4:
        status = "Da osservare"
    else:
        status = "Poco chiaro"

    lesson = build_lesson(symbol, price, support, resistance, vol_ratio, ctype, reasons)

    return {
        "ticker": symbol,
        "score": score,
        "status": status,
        "price": price,
        "support": support,
        "resistance": resistance,
        "volume_ratio": vol_ratio,
        "candle_type": ctype,
        "reasons": reasons,
        "lesson": lesson,
    }


def build_lesson(symbol, price, support, resistance, vol_ratio, ctype, reasons):
    text = []
    text.append(f"Il grafico di {symbol} oggi è interessante perché permette di studiare più elementi insieme.")
    text.append(f"Il prezzo attuale è circa {price:.2f}. Il supporto recente è in area {support:.2f}, mentre la resistenza recente è in area {resistance:.2f}.")
    text.append(f"La candela più recente è classificabile come: {ctype}.")
    text.append(f"Il volume è {vol_ratio:.2f}x rispetto alla media a 20 periodi.")

    if abs(price - support) / support < 0.05:
        text.append("La lezione principale: il prezzo è vicino a un supporto, ma un supporto non è un segnale automatico. Bisogna osservare la reazione.")
    elif abs(price - resistance) / resistance < 0.05:
        text.append("La lezione principale: il prezzo è vicino a una resistenza. Qui bisogna osservare se il mercato rompe con volume o viene respinto.")
    elif vol_ratio > 1.5:
        text.append("La lezione principale: quando il volume aumenta, il movimento del prezzo diventa più significativo.")

    if reasons:
        text.append("Indizi rilevati: " + " ".join(reasons[:3]))

    text.append("Domanda per te: se domani comparisse una candela verde ampia con volume superiore alla media, la tua lettura diventerebbe più rialzista o resteresti prudente?")
    return "\n\n".join(text)


# ----------------------------
# CHARTS
# ----------------------------

def make_chart(df: pd.DataFrame, symbol: str):
    support, resistance = support_resistance(df)

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["time"],
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name=symbol,
    ))

    fig.add_trace(go.Scatter(x=df["time"], y=df["ma20"], name="MA20", mode="lines"))
    fig.add_trace(go.Scatter(x=df["time"], y=df["ma50"], name="MA50", mode="lines"))

    fig.add_hline(y=support, line_dash="dot", annotation_text=f"Supporto 60: {support:.2f}")
    fig.add_hline(y=resistance, line_dash="dot", annotation_text=f"Resistenza 60: {resistance:.2f}")

    fig.update_layout(
        height=650,
        title=f"{symbol} - Grafico tutor",
        xaxis_rangeslider_visible=False,
        yaxis_title="Prezzo",
    )
    return fig


def make_volume_chart(df: pd.DataFrame, symbol: str):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["time"], y=df["volume"], name="Volume"))
    fig.add_trace(go.Scatter(x=df["time"], y=df["vol20"], name="Volume medio 20", mode="lines"))
    fig.update_layout(height=260, title=f"{symbol} - Volume", yaxis_title="Volume")
    return fig


# ----------------------------
# DIARY
# ----------------------------

def save_lesson(row: dict):
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ticker": row["ticker"],
        "score": row["score"],
        "status": row["status"],
        "price": row.get("price"),
        "support": row.get("support"),
        "resistance": row.get("resistance"),
        "volume_ratio": row.get("volume_ratio"),
        "candle_type": row.get("candle_type"),
        "lesson": row.get("lesson"),
    }

    df = pd.DataFrame([entry])
    if DIARY_FILE.exists():
        df.to_csv(DIARY_FILE, mode="a", index=False, header=False)
    else:
        df.to_csv(DIARY_FILE, index=False)


def load_diary():
    if DIARY_FILE.exists():
        return pd.read_csv(DIARY_FILE)
    return pd.DataFrame()


# ----------------------------
# QUIZ
# ----------------------------

QUIZ = [
    {
        "question": "Una candela con corpo piccolo e ombra inferiore molto lunga vicino a un supporto può indicare...",
        "options": ["Possibile reazione dei compratori", "Volume nullo", "Breakout automatico"],
        "answer": "Possibile reazione dei compratori",
        "explanation": "L'ombra inferiore lunga indica che i venditori hanno spinto giù, ma i compratori hanno riportato il prezzo più in alto.",
    },
    {
        "question": "Perché il volume è importante?",
        "options": ["Perché misura il numero di scambi", "Perché indica il prezzo massimo", "Perché sostituisce lo stop loss"],
        "answer": "Perché misura il numero di scambi",
        "explanation": "Il volume misura quante azioni sono state scambiate. Un movimento con volume alto è più credibile.",
    },
    {
        "question": "Un supporto è...",
        "options": ["Una zona dove il prezzo ha reagito in passato", "Una garanzia che il prezzo salirà", "Il prezzo massimo storico"],
        "answer": "Una zona dove il prezzo ha reagito in passato",
        "explanation": "Il supporto è una zona di osservazione, non un segnale automatico.",
    },
    {
        "question": "La frase corretta è...",
        "options": ["Non comprare il supporto, studia la reazione al supporto", "Compra sempre il supporto", "Compra sempre dopo una candela rossa"],
        "answer": "Non comprare il supporto, studia la reazione al supporto",
        "explanation": "Un supporto può rompersi. La reazione successiva è molto più informativa.",
    },
]


# ----------------------------
# UI
# ----------------------------

st.title("🎓 Market Tutor AI V5")
st.caption("Tutor didattico per analisi tecnica. Non genera segnali buy/sell: insegna a leggere trend, candele, supporti, resistenze e volume.")

with st.sidebar:
    st.header("Impostazioni")
    symbols_text = st.text_area("Watchlist", "\n".join(DEFAULT_WATCHLIST), height=180)
    period = st.selectbox("Periodo", ["6mo", "1y", "2y", "5y"], index=1)
    interval = st.selectbox("Timeframe", ["1d", "1wk"], index=0)
    if st.button("Aggiorna dati"):
        st.cache_data.clear()

symbols = [s.strip().upper() for s in symbols_text.splitlines() if s.strip()]

tabs = st.tabs(["🏆 Classifica", "🎓 Lezione del giorno", "📈 Grafico tutor", "🧠 Quiz", "📖 Diario"])

data = {}
analysis = []

for sym in symbols:
    try:
        df = fetch_yahoo(sym, period, interval)
        data[sym] = df
        analysis.append(analyze_symbol(sym, df))
    except Exception as e:
        analysis.append({
            "ticker": sym,
            "score": 0,
            "status": "Errore dati",
            "lesson": str(e),
        })

analysis = sorted(analysis, key=lambda x: x.get("score", 0), reverse=True)

with tabs[0]:
    st.subheader("Classifica didattica della watchlist")

    rows = []
    for a in analysis:
        rows.append({
            "Ticker": a["ticker"],
            "Score": a.get("score", 0),
            "Lettura": a.get("status", ""),
            "Prezzo": round(a.get("price", 0), 2) if a.get("price") else None,
            "Supporto": round(a.get("support", 0), 2) if a.get("support") else None,
            "Resistenza": round(a.get("resistance", 0), 2) if a.get("resistance") else None,
            "Volume/media": round(a.get("volume_ratio", 0), 2) if a.get("volume_ratio") else None,
            "Candela": a.get("candle_type", ""),
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.info("Score alto = grafico interessante da studiare. Non significa comprare.")

with tabs[1]:
    st.subheader("🎓 Lezione del giorno")

    if analysis:
        best = analysis[0]
        st.markdown(f"## {best['ticker']} — {best.get('status', '')}")
        st.metric("Score didattico", f"{best.get('score', 0)}/10")

        st.write(best.get("lesson", ""))

        if st.button("Salva questa lezione nel diario"):
            save_lesson(best)
            st.success("Lezione salvata nel diario.")

with tabs[2]:
    st.subheader("📈 Grafico tutor")

    selected = st.selectbox("Scegli ticker", [a["ticker"] for a in analysis])

    if selected in data:
        df = data[selected]
        a = next(x for x in analysis if x["ticker"] == selected)

        st.plotly_chart(make_chart(df, selected), use_container_width=True)
        st.plotly_chart(make_volume_chart(df, selected), use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prezzo", f"{a.get('price', 0):.2f}")
        c2.metric("Supporto", f"{a.get('support', 0):.2f}")
        c3.metric("Resistenza", f"{a.get('resistance', 0):.2f}")
        c4.metric("Volume/media", f"{a.get('volume_ratio', 0):.2f}x")

        st.subheader("Spiegazione del grafico")
        for r in a.get("reasons", []):
            st.write("• " + r)

        st.markdown("### Commento tutor")
        st.write(a.get("lesson", ""))

with tabs[3]:
    st.subheader("🧠 Quiz del giorno")

    if "quiz_index" not in st.session_state:
        st.session_state.quiz_index = random.randint(0, len(QUIZ) - 1)

    q = QUIZ[st.session_state.quiz_index]
    st.write(q["question"])
    answer = st.radio("Scegli risposta", q["options"], key="quiz_answer")

    if st.button("Controlla risposta"):
        if answer == q["answer"]:
            st.success("Corretto.")
        else:
            st.error(f"Non corretto. Risposta giusta: {q['answer']}")
        st.info(q["explanation"])

    if st.button("Nuova domanda"):
        st.session_state.quiz_index = random.randint(0, len(QUIZ) - 1)
        st.rerun()

with tabs[4]:
    st.subheader("📖 Diario delle lezioni")

    diary = load_diary()
    if diary.empty:
        st.write("Il diario è vuoto. Salva una lezione dalla tab 'Lezione del giorno'.")
    else:
        st.dataframe(diary.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)

        csv = diary.to_csv(index=False).encode("utf-8")
        st.download_button("Scarica diario CSV", csv, "market_tutor_diary.csv", "text/csv")
