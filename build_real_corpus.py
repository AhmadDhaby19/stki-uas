"""Bangun korpus nyata dari intanm/indonesian-financial-topic-classification-dataset.

Ambil contoh per label secara seimbang dari train+validation, petakan LABEL_n
ke nama topic, tulis data/corpus.jsonl (field: id, title, text, source, topic).
ground truth untuk eval = kecocokan topic (label asli dataset).
"""

import html
import json
import random
from pathlib import Path
from collections import Counter

random.seed(20261119)

LABELS = {
    0: "Analyst Update", 1: "Fed | Central Banks", 2: "Company | Product News",
    3: "Treasuries | Corporate Debt", 4: "Dividend", 5: "Earnings",
    6: "Energy | Oil", 7: "Financials", 8: "Currencies", 9: "General News | Opinion",
    10: "Gold | Metals | Materials", 11: "IPO", 12: "Legal | Regulation",
    13: "M&A | Investments", 14: "Macro", 15: "Markets",
    16: "Politics", 17: "Personnel Change", 18: "Stock Commentary", 19: "Stock Movement",
}

BASE = Path(__file__).parent
REAL = BASE / "data" / "real"
TARGET_TOTAL = 3000  # dokumen korpus nyata
LABEL_MIN = 150      # ambil semua label >= jumlah ini apa adanya

out = []
for split in ["train", "validation", "test"]:
    p = REAL / f"{split}.jsonl"
    if p.exists():
        with p.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                d["_split"] = split
                out.append(d)

# De-duplikasi by teks dinormalisasi sebelum alokasi (dataset berisi tweet
# kembar). Simpan kemunculan pertama saja.
by_label = {}
seen_text = set()
for d in out:
    text = (d["text"] or "").strip()
    if len(text) < 40:
        continue
    key = " ".join(text.lower().split())
    if key in seen_text:
        continue
    seen_text.add(key)
    by_label.setdefault(int(d["label"]), []).append(d)

# Per-label minimum allocation (LABEL_MIN), sisanya dibagi rata proporsional.
# Shuffle tiap label SEKALI agar slice [:take] dan [take:] tidak tumpang tindih.
picked = []
remaining = TARGET_TOTAL
for label, docs in sorted(by_label.items()):
    random.shuffle(docs)
    take = min(LABEL_MIN, len(docs))
    picked.extend(docs[:take])
    remaining -= take

rest_pool = [d for _, docs in sorted(by_label.items()) for d in docs[LABEL_MIN:]]
random.shuffle(rest_pool)
picked.extend(rest_pool[:max(0, remaining)])

random.shuffle(picked)
out_docs = []
for d in picked:
    # Dataset sumber menyimpan entitas HTML mentah (mis. "S&amp;P"); decode ke teks asli.
    text = html.unescape((d["text"] or "").strip())
    topic = LABELS.get(int(d["label"]), f"LABEL_{d['label']}")
    out_docs.append({
        "id": len(out_docs) + 1,
        "title": text[:90].rsplit(" ", 1)[0],
        "text": text,
        "source": "Indonesian Financial News (intanm, Apache-2.0)",
        "topic": topic,
    })

with open(BASE / "data" / "corpus.jsonl", "w", encoding="utf-8") as f:
    for d in out_docs:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

print(f"Wrote {len(out_docs)} real documents")
print("distribusi topic:", dict(Counter(d["topic"] for d in out_docs)))
