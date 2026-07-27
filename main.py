from utils import generate_dataset, train_logreg, evaluate_model, plot_feature_importance

FITUR = [
    "jam_berangkat_menit",
    "durasi_persiapan",
    "jarak_tempuh_km",
    "cuaca_hujan",
    "akhir_pekan",
]

def main():
    print("=== CommutePredict: Klasifikasi Risiko Keterlambatan ===\n")

    print("[1/4] Membuat dataset...")
    df = generate_dataset(n_hari=35, save_path="Dataset/dataset.csv")
    print(f"Dataset tersimpan di Dataset/dataset.csv ({len(df)} baris)\n")


    print("[2/4] Melatih model Logistic Regression...")
    model, X_test, y_test = train_logreg(df, FITUR)
    print("Model selesai dilatih.\n")


    print("[3/4] Mengevaluasi model...")
    hasil_teks, akurasi, cm, report = evaluate_model(model, X_test, y_test, FITUR)
    print(hasil_teks)
    print("\nHasil analisis tersimpan di output/analysis_result.txt\n")


    print("[4/4] Membuat grafik bobot fitur...")
    plot_feature_importance(model, FITUR)
    print("Grafik tersimpan di output/output_graph.png\n")
    

    print("=== Selesai ===")


if __name__ == "__main__":
    main()