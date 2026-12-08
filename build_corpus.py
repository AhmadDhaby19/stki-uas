"""Build demo Indonesian corpus (JSONL) for the two-stage retrieval search engine.

Produces data/corpus.jsonl with fields: id, title, text, source, topic.
Corpus = abstract-style documents about Information Retrieval / NLP / ML in
Indonesian, so the demo search engine works out of the box.

Tiap dokumen tetap satu topic (ground truth eval = kecocokan topic), tetapi
kalimat disusun dari komponen acak (pembuka + substansi topic + penutup)
agar dokumen tidak repetitif.
"""

import json
import random
from pathlib import Path

BASE = Path(__file__).parent
random.seed(20261119)

OPENERS = [
    "Penelitian ini membahas", "Artikel ini mengkaji", "Studi ini mengevaluasi",
    "Karya ilmiah ini mengulas", "Riset berikut menelaah", "Tulisan ini menyajikan analisis tentang",
    "Publikasi ini memaparkan", "Esai ilmiah ini membahas",
]

CLOSERS = [
    "Hasil eksperimen menunjukkan peningkatan kinerja yang signifikan terhadap baseline.",
    "Evaluasi dilakukan menggunakan koleksi data berskala besar dengan metrik standar.",
    "Temuan ini menegaskan efektivitas pendekatan yang diusulkan pada skenario nyata.",
    "Eksperimen komparatif membuktikan keunggulan metode yang diperkenalkan.",
    "Analisis mendalam memperlihatkan trade-off antara akurasi dan efisiensi komputasi.",
    "Hasil pengujian pada data berbahasa Indonesia menunjukkan hasil yang konsisten.",
    "Diskusi menyoroti implikasi praktis bagi pengembangan sistem serupa.",
    "Pengujian lanjutan direncanakan untuk memvalidasi generalisasi temuan ini.",
]

TOPICS = [
    ("Information Retrieval", [
        "sistem temu kembali informasi memetakan kebutuhan informasi pengguna ke kumpulan dokumen yang relevan",
        "model ruang vektor merepresentasikan dokumen dan kueri sebagai vektor bobot term dalam ruang multidimensi",
        "algoritma pencarian boolean menggunakan operator logika AND OR dan NOT untuk mengombinasikan term dalam kueri",
        "model temu kembali probabilistik mengestimasi peluang sebuah dokumen relevan terhadap kueri",
        "indeks terbalik menyimpan pemetaan term ke daftar dokumen sehingga pencarian berjalan efisien",
        "ekspansi kueri menambahkan term relevan agar cakupan pencarian lebih luas",
        "relevance feedback memanfaatkan penilaian dokumen oleh pengguna untuk memperbaiki hasil pencarian",
        "crawler web mengambil halaman secara sistematis untuk membangun koleksi dokumen yang dapat dicari",
        "tokenisasi kueri memecah permintaan pengguna menjadi satuan term yang dapat diindeks",
        "evaluasi sistem temu kembali menggunakan koleksi uji dengan label relevansi dari penilai ahli",
    ]),
    ("Text Preprocessing", [
        "tahap preprocessing teks mencakup tokenisasi case folding stopword removal dan stemming",
        "algoritma Nazief-Adriani merupakan algoritma stemming bahasa Indonesia yang banyak digunakan",
        "stopword bahasa Indonesia seperti kata penghubung dan preposisi dihilangkan karena tidak membawa informasi",
        "tokenisasi memisahkan teks menjadi token kata dan tanda baca",
        "normalisasi teks mencakup konversi angka singkatan dan kata berimbuhan ke bentuk dasarnya",
        "case folding menyeragamkan huruf kapital menjadi huruf kecil agar pencocokan term konsisten",
        "filtering menghapus token yang tidak informatif seperti angka dan simbol dari daftar term",
        "stemming mengembalikan kata berimbuhan ke kata dasar sehingga memperbesar peluang pencocokan",
        "part-of-speech tagging membantu mengidentifikasi kelas kata untuk tahap analisis lanjutan",
        "dataset bersih hasil preprocessing meningkatkan kualitas latih model downstream",
    ]),
    ("Vector Space Model", [
        "bobot TF-IDF menggabungkan frekuensi term dalam dokumen dengan invers frekuensi term pada korpus",
        "cosine similarity mengukur sudut antara vektor dokumen dan vektor kueri",
        "normalisasi panjang dokumen mencegah bias terhadap dokumen yang lebih panjang",
        "pivoted length normalization memodifikasi bobot dokumen untuk mengurangi bias panjang",
        "representasi sparse dari matriks dokumen-term efisien untuk korpus berukuran besar",
        "vektor dokumen terbentuk dari gabungan bobot seluruh term unik dalam dokumen",
        "term frequency saturasi mencegah term yang sangat sering muncul mendominasi skor",
        "invers document frequency menurunkan bobot term yang terlalu umum di korpus",
        "query vector dibentuk dengan cara yang sama seperti document vector agar dapat dibandingkan",
        "dimensionality reduction memperkecil ukuran vektor tanpa mengubah makna semantik secara signifikan",
    ]),
    ("BM25", [
        "Okapi BM25 merupakan pengembangan dari model probabilistik temu kembali informasi",
        "parameter k1 pada BM25 mengatur saturasi frekuensi term dalam dokumen",
        "parameter b pada BM25 mengontrol pengaruh normalisasi panjang dokumen",
        "skor BM25 dihitung dari jumlah term kueri yang cocok dengan bobot IDF tiap term",
        "pencarian leksikal BM25 menjadi baseline standar pada evaluasi TREC",
        "IDF pada BM25 menghukum term yang muncul pada terlalu banyak dokumen",
        "varian BM25+ menambahkan konstanta bawah untuk menghindari skor terlalu rendah pada term langka",
        "panjang rata-rata dokumen korpus menjadi faktor normalisasi dalam perhitungan BM25",
        "BM25 efisien untuk korpus besar karena hanya memerlukan statistik term dan panjang dokumen",
        "tuning parameter k1 dan b secara eksperimental berpengaruh pada kualitas peringkat",
    ]),
    ("Semantic Retrieval", [
        "dense passage retrieval menggunakan transformer untuk menghasilkan embedding semantik dokumen",
        "model dual-encoder mengkodekan kueri dan dokumen terpisah lalu menghitung kemiripan kosinus",
        "cross-encoder menerima pasangan kueri dan dokumen sekaligus menghasilkan skor relevansi yang akurat",
        "model embedding multibahasa seperti paraphrase-multilingual-MiniLM mendukung bahasa Indonesia",
        "vector database seperti FAISS menyimpan embedding dokumen agar pencarian semantik cepat",
        "embedding kalimat menangkap makna semantik yang tidak tertangkap pencocokan term leksikal",
        "bi-encoder mempercepat inferensi karena dokumen dapat dienkode di muka dan disimpan",
        "fine-tuning encoder pada pasangan kueri-dokumen meningkatkan relevansi hasil",
        "approximate nearest neighbor search mempercepat pencarian pada jutaan embedding",
        "semantic search unggul pada kueri yang menggunakan sinonim atau parafrase",
    ]),
    ("Reranking", [
        "tahap kedua pipeline retrieval melakukan reranking pada kandidat atas hasil tahap pertama",
        "two-stage retrieval memadukan kecepatan leksikal dengan ketepatan semantik",
        "reranking hanya pada top-K kandidat jauh lebih murah dibanding menerapkan cross-encoder ke seluruh korpus",
        "learning to rank menggunakan fitur relevansi untuk melatih model perangkingan dokumen",
        "fusion skor BM25 dan skor semantik meningkatkan kualitas urutan hasil akhir",
        "min-max normalization menyamakan skala skor leksikal dan semantik sebelum digabung",
        "reciprocal rank fusion menggabungkan peringkat dari beberapa retriever tanpa bobot eksplisit",
        "kandidat yang lolos tahap pertama menentukan batas atas kualitas hasil akhir",
        "reranking efektif memindahkan dokumen relevan yang terlewat di peringkat bawah ke posisi atas",
        "kombinasi sparse dan dense retrieval dikenal sebagai hybrid retrieval",
    ]),
    ("RAG dan Chatbot", [
        "retrieval augmented generation menggabungkan mesin pencari dokumen dengan model bahasa besar",
        "sistem tanya jawab berbasis dokumen menyertakan sitasi sumber pada setiap jawaban",
        "grounding jawaban pada dokumen yang ditemukan mengurangi halusinasi model bahasa",
        "arsitektur RAG terdiri dari retriever generator dan basis pengetahuan berisi korpus teks",
        "hybrid retrieval memadukan skor BM25 dan skor semantik untuk meningkatkan recall",
        "chunking membagi dokumen panjang menjadi potongan kecil agar konteks muat dalam prompt",
        "sitasi pasal pada jawaban chatbot regulasi meningkatkan kepercayaan pengguna",
        "retriever yang akurat menentukan kualitas jawaban akhir sistem RAG",
        "evaluasi RAG mengukur faithfulness answer relevancy dan context precision",
        "knowledge base kampus seperti SOP dan peraturan menjadi sumber jawaban chatbot akademik",
    ]),
    ("Evaluasi IR", [
        "metrik presisi mengukur proporsi dokumen relevan dari seluruh dokumen yang ditemukan",
        "metrik recall mengukur proporsi dokumen relevan yang berhasil ditemukan",
        "mean average precision dirata-ratakan terhadap seluruh kueri uji dalam koleksi evaluasi",
        "normalized discounted cumulative gain memperhitungkan posisi peringkat dokumen relevan",
        "mean reciprocal rank menilai peringkat dokumen relevan pertama yang ditemukan sistem",
        "F1 menggabungkan presisi dan recall dalam satu angka tunggal",
        "interpolated precision menelusuri kurva presisi-recall pada sebelas titik recall",
        "qrels atau judged relevance menjadi dasar perhitungan semua metrik IR",
        "evaluasi TREC dan CLEF menjadi standar emas koleksi uji temu kembali informasi",
        "latency rata-rata kueri dan penggunaan memori menjadi metrik efisiensi sistem",
    ]),
    ("Natural Language Processing", [
        "pemrosesan bahasa alami bahasa Indonesia menghadapi tantangan morfologi yang kompleks",
        "penandaan kelas kata atau POS tagging membantu memahami struktur kalimat bahasa Indonesia",
        "named entity recognition mengidentifikasi nama orang organisasi dan lokasi dalam teks",
        "klasifikasi teks multilingual menggunakan transformer yang dilatih pada banyak bahasa",
        "analisis sentimen mengklasifikasikan opini pengguna menjadi positif netral atau negatif",
        "word embedding menangkap hubungan semantik antar kata dalam ruang vektor",
        "machine translation menerjemahkan teks antarbahasa secara otomatis",
        "text summarization menghasilkan ringkasan otomatis dari dokumen panjang",
        "question answering mengekstrak jawaban dari korpus teks berdasarkan pertanyaan pengguna",
        "dependency parsing menganalisis hubungan gramatikal antar kata dalam kalimat",
    ]),
    ("Machine Learning", [
        "algoritma pembelajaran mesin supervised membutuhkan data berlabel untuk pelatihan",
        "jaringan saraf tiruan berlapis mempelajari representasi fitur secara otomatis",
        "model transformer menggunakan mekanisme attention untuk menangkap ketergantungan antar kata",
        "fine-tuning model bahasa menjadi praktik umum untuk menyesuaikan model dengan domain spesifik",
        "quantization model mengurangi ukuran memori tanpa menurunkan akurasi secara signifikan",
        "overfitting terjadi saat model terlalu hafal data latih dan gagal generalisasi",
        "cross-validation membagi data menjadi lipatan untuk estimasi performa yang stabil",
        "feature engineering mengubah data mentah menjadi fitur yang informatif bagi model",
        "hyperparameter tuning mencari konfigurasi terbaik secara sistematis",
        "regularization seperti dropout dan weight decay mencegah overfitting pada jaringan dalam",
    ]),
]

SOURCES = ["Jurnal Nasional", "Prosiding Seminar", "Repository Kampus", "Konferensi Internasional", "Buku Ajar"]

TARGET_DOCS = 1500
out = []
doc_id = 1
per_topic = TARGET_DOCS // len(TOPICS) + 1
for topic, sentences in TOPICS:
    for i in range(per_topic):
        if len(out) >= TARGET_DOCS:
            break
        main = random.choice(sentences)
        peers = [s for s in sentences if s != main]
        support = random.sample(peers, k=min(2, len(peers)))
        text = f"{random.choice(OPENERS)} {main}. " + " ".join(s.capitalize() + "." for s in support) + " " + random.choice(CLOSERS)
        title = f"{topic}: {main.split(',')[0].capitalize()[:72]}"
        out.append({
            "id": doc_id,
            "title": title,
            "text": text,
            "source": SOURCES[(doc_id - 1) % len(SOURCES)],
            "topic": topic,
        })
        doc_id += 1

(BASE / "data").mkdir(exist_ok=True)
# ponytail: korpus demo sintetis; ganti dengan korpus skripsi/berita nyata + qrels manusia untuk angka publikasi.
with open(BASE / "data" / "corpus.jsonl", "w", encoding="utf-8") as f:
    for d in out:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

print(f"Wrote {len(out)} documents to data/corpus.jsonl")