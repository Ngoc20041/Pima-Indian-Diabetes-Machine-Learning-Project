# =======================================================
# I. IMPORT CÁC THƯ VIỆN CẦN THIẾT
# =======================================================
import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
# Thư viện học máy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# Các hàm đánh giá mô hình
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, recall_score, precision_score

# Tắt cảnh báo để giữ log gọn
warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

# =======================================================
# II. CẤU HÌNH DATASET
# =======================================================
# DATASET_CONFIGS = [
#     {
#         'file': 'Pima-Indians-Diabetes.csv',
#         'target': 'Outcome',
#         'header': 0,
#         'cols': [
#             'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
#             'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
#         ],
#         'zero_cols': ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI'],
#     },
# ]
DATASET_CONFIGS = [
    {
        'file': 'Pima-Indians-Diabetes.csv',
        'target': 'Outcome',
        'header': 0,
        'cols': ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI',
                 'DiabetesPedigreeFunction', 'Age', 'Outcome'],
        'zero_cols': ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI'],
    },
    # {
    #     'file': 'Early-Stage-Diabetes-Prediction.csv',
    #     'target': 'class',
    #     'header': 0,
    #     'zero_cols': [],
    # },
    # {
    #     'file': 'Diabetes_binary_5050split_health_indicators_BRFSS2021.csv',
    #     'target': 'Diabetes_binary',
    #     'header': 0,
    #     'zero_cols': [],
    # },
    # {
    #     'file': 'Diabetes_prediction_dataset.csv',
    #     'target': 'diabetes',
    #     'header': 0,
    #     'zero_cols': [],
    # },
    # Bộ dữ liệu 3 lớp (0:Không, 1:Tiền, 2:Có). Sẽ chuyển thành 0/1 sau khi đọc.
    # {
    #     'file': 'Diabetes_012_health_indicators_BRFSS2015.csv',
    #     'target': 'Diabetes_012',
    #     'header': 0,
    #     'zero_cols': [],
    # }
]

# =======================================================
# III. CẤU HÌNH CÁC MÔ HÌNH HỌC MÁY
# =======================================================
MODELS = {
    "Logistic Regression": LogisticRegression(random_state=42, solver='liblinear', class_weight='balanced'),
    "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    "Random Forest": RandomForestClassifier(random_state=42, class_weight='balanced'),
    "SVM": SVC(kernel='rbf', random_state=42, probability=True),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}


ALL_RESULTS = []

# =======================================================
# IV. VÒNG LẶP XỬ LÝ VÀ HUẤN LUYỆN
# =======================================================
print("--- BẮT ĐẦU QUY TRÌNH HUẤN LUYỆN ---")

for config in DATASET_CONFIGS:
    filename = config['file']
    target_col = config['target']

    # 1️⃣ Đọc dữ liệu
    try:
        if 'cols' in config:
            df = pd.read_csv(f'data/{filename}', header=config['header'], names=config['cols'])
        else:
            df = pd.read_csv(f'data/{filename}', header=config['header'])
    except Exception as e:
        print(f"Lỗi khi đọc {filename}: {e}")
        continue
    pd.set_option('display.max_columns', None)  # Hiển thị tất cả các cột
    pd.set_option('display.width', 1000)  # Tăng độ rộng console
    pd.set_option('display.max_rows', 10)  # Giới hạn số dòng khi in (tuỳ ý)

    # 2️⃣ Tiền xử lý dữ liệu
    print("=" * 60)
    print(f"📊 THÔNG TIN BAN ĐẦU CỦA DATASET: {filename}")
    print("=" * 60)
    print(df.info())
    print("\n📌 5 dòng đầu:")
    print(df.head())

    # Kiểm tra giá trị thiếu hoặc 0
    print("\n🔎 Số lượng giá trị 0 hoặc NaN:")
    for col in config['zero_cols']:
        if col in df.columns:
            n_zero = (df[col] == 0).sum()
            n_na = df[col].isna().sum()
            print(f"{col}: 0={n_zero}, NaN={n_na}")

    # Chuyển các cột số sang float/int nếu cần
    for col in df.columns:
        if df[col].dtype == 'object' and col != target_col:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Thay giá trị 0 không hợp lý bằng median
    for col in config['zero_cols']:
        if col in df.columns:
            median_val = df[col][df[col] != 0].median()
            df.loc[df[col] == 0, col] = median_val

    # Label Encoding cho các cột object còn lại (nếu có)
    for col in df.select_dtypes(include=['object']).columns:
        if col != target_col:
            df[col] = LabelEncoder().fit_transform(df[col])

    # Kiểm tra lại kiểu dữ liệu
    print("\n✅ SAU KHI TIỀN XỬ LÝ:")
    print(df.info())
    print("\n📌 5 dòng đầu sau tiền xử lý:")
    print(df.head())
    print("\n🔎 Số lượng giá trị 0 hoặc NaN:")
    for col in config['zero_cols']:
        if col in df.columns:
            n_zero = (df[col] == 0).sum()
            n_na = df[col].isna().sum()
            print(f"{col}: 0={n_zero}, NaN={n_na}")

    # Phân phối nhãn
    if target_col in df.columns:
        df = df[df[target_col].isin([0, 1])]
        df[target_col] = df[target_col].astype(int)
        print("\nPhân phối nhãn (class):")
        print(df[target_col].value_counts(normalize=True).round(3))

    # Mã hóa nhãn dạng chữ
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = LabelEncoder().fit_transform(df[col])

    # Thay giá trị 0 không hợp lý bằng median
    for col in config['zero_cols']:
        median_val = df[col][df[col] != 0].median()
        df.loc[df[col] == 0, col] = median_val

    # Đảm bảo cột target chỉ có 0 và 1
    df = df[df[target_col].isin([0, 1])].copy()
    df[target_col] = df[target_col].astype(int)

    print(f"Kích thước sau xử lý: {df.shape}")
    print("Phân phối nhãn (class):")
    print(df[target_col].value_counts(normalize=True).round(3))

    # 3️⃣ CHUẨN HÓA DỮ LIỆU + CHIA TẬP TRAIN/TEST + CÂN BẰNG SMOTE

    # Chuẩn hóa dữ liệu theo công thức: x' = (x - mean) / std
    X = df.drop(columns=[target_col])
    y = df[target_col]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # Chia dữ liệu: 80% train, 20% test
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

    # Cân bằng dữ liệu bằng SMOTE
    print("\n📊 Cân bằng dữ liệu bằng SMOTE...")
    print("Trước khi cân bằng:", y_train.value_counts().to_dict())

    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    print("Sau khi cân bằng:", y_train_bal.value_counts().to_dict())
    # # Vẽ biểu đồ phân phối trước/sau SMOTE
    # fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # sns.countplot(x=y_train, ax=axes[0], palette="pastel")
    # axes[0].set_title("Trước SMOTE")
    # sns.countplot(x=y_train_bal, ax=axes[1], palette="pastel")
    # axes[1].set_title("Sau SMOTE")
    # plt.show()

    # Dùng dữ liệu đã cân bằng để huấn luyện
    X_train, y_train = X_train_bal, y_train_bal

    # 4️⃣ Huấn luyện mô hình
    for model_name, model in MODELS.items():
        print(f"→ Huấn luyện mô hình: {model_name}")
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Lấy xác suất để tính ROC-AUC
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                y_proba = model.decision_function(X_test)
            else:
                y_proba = y_pred

            # 5️⃣ Tính các chỉ số đánh giá
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_test, y_proba) if len(np.unique(y_proba)) > 1 else np.nan

            # Lưu kết quả
            ALL_RESULTS.append({
                'Dataset': filename,
                'Model': model_name,
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1-score': f1,
                'ROC-AUC': roc_auc
            })

        except Exception as e:
            print(f"Lỗi khi huấn luyện {model_name}: {e}")

# =======================================================
# V. HIỂN THỊ KẾT QUẢ TỔNG HỢP
# =======================================================
if not ALL_RESULTS:
    print("\n⚠️ Không có kết quả nào.")
else:
    final_df = pd.DataFrame(ALL_RESULTS)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC']

    final_df_pivot = final_df.pivot_table(
        index=["Dataset", "Model"],
        values=metrics,
        aggfunc="mean"  # nếu có nhiều dòng cho 1 model, sẽ lấy trung bình
    ).round(4)

    print("=" * 55)
    print("📊 BẢNG TỔNG HỢP HIỆU SUẤT MÔ HÌNH")
    print("=" * 55)
    print(final_df_pivot)

    # =======================================================
    # VI. VẼ BIỂU ĐỒ GỘP CHO MỖI DATASET
    # =======================================================
    import matplotlib.ticker as mticker

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC']

    # Chuyển dữ liệu từ dạng wide sang long để vẽ grouped bar chart
    final_melted = final_df.melt(
        id_vars=["Dataset", "Model"],
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    # Vẽ biểu đồ: mỗi dataset một biểu đồ riêng
    for dataset_name, subset in final_melted.groupby("Dataset"):
        plt.figure(figsize=(10, 6))
        ax = sns.barplot(
            data=subset,
            x="Model", y="Score", hue="Metric",
            palette="Set2"
        )

        # Hiển thị giá trị trên từng cột
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", label_type="edge", fontsize=8, padding=2)

        # Thiết lập tiêu đề và trục
        plt.title(f"📊 Hiệu suất mô hình trên dataset: {dataset_name}", fontsize=14)
        plt.xlabel("Mô hình", fontsize=12)
        plt.ylabel("Giá trị", fontsize=12)
        plt.xticks(rotation=15)
        plt.ylim(0, 1.05)
        plt.legend(title="Chỉ số", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(axis="y", linestyle="--", alpha=0.6)

        plt.tight_layout()
        plt.show()
