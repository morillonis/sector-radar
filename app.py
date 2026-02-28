import streamlit as st
import pandas as pd
import re
import plotly.express as px
from ntscraper import Nitter
from transformers import pipeline

st.set_page_config(page_title="X Sector Radar", layout="wide")
st.title("🚀 X Sector Radar - Solo cuentas >250k seguidores")
st.markdown("**100% GRATIS • Sin login • Sin tu cuenta**")

CATEGORIES = {
    "📰 Noticias Generales": ["CNBC", "Bloomberg", "zerohedge", "unusual_whales", "DeItaone", "MarketWatch", "Benzinga"],
    "🧬 Biomédicina": ["EricTopol", "adamfeuerstein", "FierceBiotech"],
    "💻 Tecnológicas": ["CathieDWood", "pmarca", "a16z", "ARKInvest"],
    "⛏️ Metales": ["PeterLBrandt", "KitcoNews", "GoldSilver_com"],
    "📊 ETFs": ["unusual_whales", "ETFtrends", "ARKInvest"],
    "🛡️ Aseguradoras": ["GlobeLife", "NewYorkLife"],
    "🏠 Inmobiliarias": ["BiggerPockets", "grahamstephan", "BarbaraCorcoran"],
    "🚀 Empresas Espaciales": ["elonmusk", "SpaceX"],
    "⚡ Energía": ["elonmusk", "JavierBlas", "OilPrice"],
    "🤖 IA": ["elonmusk", "sama", "karpathy", "ylecun", "AndrewYNg"]
}

# ✅ FIX: cache_resource al nivel global, no dentro del botón
@st.cache_resource
def get_sentiment():
    return pipeline("sentiment-analysis", model="ProsusAI/finbert")

categoria = st.selectbox("Elige el sector", list(CATEGORIES.keys()))
keyword = st.text_input("Filtrar por palabra (ej: gold, inflow, bullish)", "")

if st.button("🔄 BUSCAR TWEETS AHORA (20 por cuenta)"):
    with st.spinner("Buscando en cuentas grandes..."):
        scraper = Nitter(log_level=1)
        tweets_data = []
        failed = []

        for acc in CATEGORIES[categoria]:
            try:
                data = scraper.get_tweets(acc, mode='user', number=20)
                for tweet in data['tweets']:
                    text = tweet['text']
                    tickers = re.findall(r'\$([A-Z]{1,5})\b', text)
                    tweets_data.append({
                        "Cuenta": f"@{acc}",
                        "Fecha": tweet['date'],
                        "Tweet": text[:280],
                        "Likes": tweet.get('stats', {}).get('likeCount', 0),
                        "Tickers": ", ".join(tickers) if tickers else "-",
                        "Enlace": f"https://x.com/{acc}/status/{tweet['id']}"
                    })
            except Exception as e:
                failed.append(acc)  # ✅ FIX: registrar fallos
                continue

        if failed:
            st.warning(f"No se pudieron obtener tweets de: {', '.join(failed)}")

        df = pd.DataFrame(tweets_data)

        if df.empty:
            st.warning("Algunos espejos están lentos. Pulsa otra vez.")
        else:
            if keyword:
                df = df[df["Tweet"].str.contains(keyword, case=False)]
                if df.empty:  # ✅ FIX: aviso si el filtro vacía el df
                    st.warning(f"Ningún tweet contiene '{keyword}'.")
                    st.stop()

            # ✅ FIX: parsear fecha correctamente
            df["Fecha"] = pd.to_datetime(df["Fecha"], errors="coerce")
            df = df.sort_values("Fecha", ascending=False)

            # ✅ FIX: inferencia en batch, mucho más rápido
            sentiment_model = get_sentiment()
            labels = [r["label"] for r in sentiment_model(df["Tweet"].tolist(), batch_size=16, truncation=True)]
            label_map = {"positive": "🟢 Alcista", "negative": "🔴 Bajista", "neutral": "⚪ Neutro"}
            df["Sentiment"] = [label_map.get(l, l) for l in labels]

            st.success(f"✅ {len(df)} tweets encontrados")
            st.dataframe(
                df[["Cuenta", "Fecha", "Sentiment", "Tickers", "Tweet", "Likes"]],
                use_container_width=True,
                hide_index=True
            )

            # ✅ FIX: gráfico con columnas explícitas
            vc = df["Cuenta"].value_counts().head(10).reset_index()
            vc.columns = ["Cuenta", "Tweets"]
            fig = px.bar(vc, x="Cuenta", y="Tweets", title="Cuentas más activas")
            st.plotly_chart(fig, use_container_width=True)

            csv = df.to_csv(index=False).encode()
            st.download_button("📥 Descargar CSV", csv, f"{categoria}_tweets.csv", "text/csv")

st.caption("App 100% gratis • ntscraper + Nitter • Grok 2026")
