import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler


def generate_dataset(n_hari=35, seed=21, save_path="Dataset/dataset.csv"):
    """ Membuat dataset retrospektif/estimasi pola keberangkatan harian. Nilai-nilai di bawah bisa disesuaikan dengan histori keberangkatan asli (jam berangkat, cuaca, dsb) agar lebih merepresentasikan data nyata. """
    np.random.seed(seed)
    rows = []
    for i in range(n_hari):
        hari_ke_minggu = i % 7  # 0-4 weekday, 5-6 weekend
        akhir_pekan = 1 if hari_ke_minggu >= 5 else 0

        # jam berangkat dalam menit setelah jam 6 pagi (0 = jam 6.00)
        jam_berangkat = round(np.random.normal(40, 15), 0)  # menit setelah jam 6
        jam_berangkat = max(0, min(jam_berangkat, 120))

        durasi_persiapan = round(np.random.normal(30, 10), 0)  # menit
        durasi_persiapan = max(10, min(durasi_persiapan, 60))

        jarak_tempuh = round(np.random.normal(8, 3), 1)  # km
        jarak_tempuh = max(1.0, min(jarak_tempuh, 20.0))

        cuaca_hujan = np.random.choice([0, 1], p=[0.65, 0.35])

        # skor risiko sintetis -> dipakai untuk menentukan label secara realistis
        skor = (
            0.35 * (jam_berangkat / 120)
            + 0.20 * cuaca_hujan
            + 0.15 * (durasi_persiapan / 60)
            + 0.20 * (jarak_tempuh / 20)
            - 0.15 * akhir_pekan  # akhir pekan biasanya lebih santai / jalanan lebih sepi
        )
        prob_telat = min(max(skor, 0.05), 0.95)
        telat = np.random.binomial(1, prob_telat)

        rows.append({
            "hari_ke": i + 1,
            "akhir_pekan": akhir_pekan,
            "jam_berangkat_menit": jam_berangkat,
            "durasi_persiapan": durasi_persiapan,
            "jarak_tempuh_km": jarak_tempuh,
            "cuaca_hujan": cuaca_hujan,
            "telat": telat,
        })

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    return df


def train_logreg(df, fitur, target="telat", test_size=0.25, seed=21):
    """Melatih model Logistic Regression dan mengembalikan model + data uji."""
    X = df[fitur]
    y = df[target]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=seed, stratify=y
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)

    return model, X_test, y_test


def evaluate_model(model, X_test, y_test, fitur, save_path="output/analysis_result.txt"):
    """Mengevaluasi model dan menyimpan hasilnya ke file teks."""
    pred = model.predict(X_test)

    akurasi = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred)
    report = classification_report(y_test, pred, zero_division=0)

    lines = []
    lines.append("=== HASIL ANALISIS MODEL - COMMUTEPREDICT ===\n")
    lines.append(f"Akurasi: {round(akurasi, 3)}\n")
    lines.append("Confusion Matrix:")
    lines.append(str(cm) + "\n")
    lines.append("Classification Report:")
    lines.append(report)
    lines.append("Bobot Fitur (pengaruh terhadap risiko keterlambatan):")
    for f, w in zip(fitur, model.coef_[0]):
        lines.append(f"{f:28s}: {w:+.3f}")

    hasil_teks = "\n".join(lines)

    with open(save_path, "w") as f:
        f.write(hasil_teks)

    return hasil_teks, akurasi, cm, report


def plot_feature_importance(model, fitur, save_path="output/output_graph.png"):
    """Membuat dan menyimpan grafik bobot fitur."""
    weights = model.coef_[0]
    colors = ["tomato" if w > 0 else "seagreen" for w in weights]

    plt.figure(figsize=(7, 4))
    plt.barh(fitur, weights, color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Bobot Fitur Logistic Regression - CommutePredict")
    plt.xlabel("Bobot (koefisien)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()