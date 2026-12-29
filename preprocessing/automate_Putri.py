import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Lokasi folder proyek
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "namadataset_raw" / "iris_raw.csv"
OUTPUT_DIR = BASE_DIR / "preprocessing" / "namadataset_preprocessing"

# Membuat folder output jika belum ada
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Membaca dataset mentah
df = pd.read_csv(RAW_PATH)

# 2. Memisahkan fitur dan target
X = df.drop(columns=["species"])
y = df["species"]

# 3. Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Standardisasi data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Mengubah hasil menjadi DataFrame
train_processed = pd.DataFrame(
    X_train_scaled,
    columns=X.columns,
    index=X_train.index
)
train_processed["species"] = y_train

test_processed = pd.DataFrame(
    X_test_scaled,
    columns=X.columns,
    index=X_test.index
)
test_processed["species"] = y_test

# 6. Menyimpan hasil preprocessing
train_processed.to_csv(OUTPUT_DIR / "iris_train.csv", index=False)
test_processed.to_csv(OUTPUT_DIR / "iris_test.csv", index=False)

# 7. Menyimpan scaler untuk digunakan kembali
joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")

print("Preprocessing berhasil!")
print("Data training:", train_processed.shape)
print("Data testing:", test_processed.shape)
