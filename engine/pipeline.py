import asyncio
import json
import os
from datetime import datetime, timezone
import numpy as np
import networkx as nx
from scipy.stats import entropy
from crawl4ai import AsyncWebCrawler

async def run_pipeline(target_url: str):
    # 1. Akuisisi Data Web (Scraping bersih ke Markdown/Teks)
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url=target_url)
        raw_text = result.markdown or ""

    # Ekstrak sinyal numerik dasar dari panjang & kepadatan informasi per blok
    blocks = [b.strip() for b in raw_text.split("\n\n") if len(b.strip()) > 20]
    signal = np.array([len(b) for b in blocks[:50]], dtype=float)
    if len(signal) < 5:
        signal = np.array([10.0, 12.0, 15.0, 14.0, 18.0])

    # 2. Analisis Kinematika & Termodinamika (Fisika Dasar)
    velocity = np.gradient(signal)          # Laju perubahan (turunan pertama)
    acceleration = np.gradient(velocity)    # Percepatan / momentum perubahan (turunan kedua)
    prob_dist = signal / np.sum(signal)
    shannon_entropy = float(entropy(prob_dist, base=2))  # Tingkat volatilitas/ketidakteraturan sistem

    # 3. Pemodelan Relasi Antar Entitas (Graf / Fisika Jaringan)
    G = nx.Graph()
    for i in range(len(signal) - 1):
        weight = abs(signal[i + 1] - signal[i])
        G.add_edge(f"node_{i}", f"node_{i+1}", weight=float(weight))
    centrality = nx.degree_centrality(G)
    top_node = max(centrality, key=centrality.get) if centrality else "none"

    # 4. Logika Early Warning System (EWS)
    mean_acc = float(np.mean(np.abs(acceleration)))
    ews_status = "CRITICAL" if mean_acc > 150 or shannon_entropy > 5.2 else (
        "WARNING" if mean_acc > 75 else "NORMAL"
    )

    # Susun ringkasan super padat (< 300 token) untuk Claude & Dashboard Infografik
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target_url": target_url,
        "metrics": {
            "sample_blocks": len(signal),
            "mean_velocity": round(float(np.mean(velocity)), 2),
            "mean_acceleration": round(mean_acc, 2),
            "system_entropy_bits": round(shannon_entropy, 3),
            "critical_network_node": top_node,
        },
        "ews_status": ews_status,
        "preview_excerpt": raw_text[:600].replace("\n", " ")
    }

    os.makedirs("output", exist_ok=True)
    with open("output/ews-report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Pipeline selesai:", json.dumps(report))

if __name__ == "__main__":
    url = os.getenv("TARGET_URL", "https://news.ycombinator.com")
    asyncio.run(run_pipeline(url))
