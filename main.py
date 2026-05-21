from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

app = FastAPI(
    title="ML Recommendation Service",
    description="Service ML untuk clustering persona dan ranking fitur homepage",
    version="1.0.0"
)

CSV_PATH = "scv_ready_1000_users.csv"
CURRENT_DATE = pd.to_datetime("2025-12-31")

FITUR_LIST = [
    "transfer",
    "tagihan_dan_isi_ulang",
    "transaksi_tanpa_kartu",
    "voucher",
    "daftar_dan_investasi",
    "travel_concierge",
    "promosi",
    "investasi"
]

ALPHA = 0.6
BETA = 0.4

df = pd.read_csv(CSV_PATH)

if "consent_personalisasi" not in df.columns:
    np.random.seed(42)
    df["consent_personalisasi"] = np.random.choice(
        [True, False],
        size=len(df),
        p=[0.9, 0.1]
    )

cluster_features = [
    "total_transactions",
    "total_transaction_amount",
    "income_tx_count",
    "expense_tx_count"
]

X = df[cluster_features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster_result"] = kmeans.fit_predict(X_scaled)

avg_tx = df.groupby("cluster_result")["total_transaction_amount"].mean().sort_values()

persona_map = {
    avg_tx.index[0]: "REGULER",
    avg_tx.index[1]: "PENGUSAHA",
    avg_tx.index[2]: "PRIORITAS"
}

df["persona_ai"] = df["cluster_result"].map(persona_map)


class BatchRequest(BaseModel):
    user_ids: List[int]


def get_fallback_homepage(persona: str):
    fallback_map = {
        "REGULER": [
            "transfer",
            "tagihan_dan_isi_ulang",
            "promosi",
            "transaksi_tanpa_kartu"
        ],
        "PRIORITAS": [
            "investasi",
            "transfer",
            "travel_concierge",
            "tagihan_dan_isi_ulang"
        ],
        "PENGUSAHA": [
            "transfer",
            "tagihan_dan_isi_ulang",
            "daftar_dan_investasi",
            "promosi"
        ]
    }

    urutan = fallback_map.get(persona, fallback_map["REGULER"])

    return [
        {
            "rank": idx,
            "feature_id": menu,
            "menu": menu,
            "score": None,
            "reason": "Urutan standar persona"
        }
        for idx, menu in enumerate(urutan, start=1)
    ]


def calculate_recommendation(user_row):
    persona = user_row["persona_ai"]
    consent = bool(user_row["consent_personalisasi"])
    total_interactions = int(user_row["total_interactions"])

    if not consent or total_interactions == 0:
        return {
            "ab_test_group": "A/B_Test_Grup_A_Statis",
            "recommendations": get_fallback_homepage(persona),
            "explanation": {
                "summary": "Homepage menggunakan urutan standar persona karena user belum memberi consent atau belum memiliki cukup interaksi.",
                "method": "Fallback by persona",
                "alpha": None,
                "beta": None
            }
        }

    scores = []

    for fitur in FITUR_LIST:
        freq_col = f"freq_{fitur}"
        last_col = f"last_{fitur}"

        freq = user_row[freq_col] if freq_col in user_row.index else 0
        last_date = user_row[last_col] if last_col in user_row.index else None

        if pd.isna(last_date) or last_date is None:
            days_ago = 999
        else:
            days_ago = (CURRENT_DATE - pd.to_datetime(last_date)).days

        scores.append({
            "fitur": fitur,
            "freq": float(freq),
            "days": float(days_ago)
        })

    df_scores = pd.DataFrame(scores)

    df_scores["n_freq"] = (
        (df_scores["freq"] - df_scores["freq"].min()) /
        (df_scores["freq"].max() - df_scores["freq"].min() + 1e-5)
    )

    df_scores["n_rec"] = 1.0 - (
        (df_scores["days"] - df_scores["days"].min()) /
        (df_scores["days"].max() - df_scores["days"].min() + 1e-5)
    )

    df_scores["final_score"] = (
        ALPHA * df_scores["n_freq"] +
        BETA * df_scores["n_rec"]
    )

    df_scores = df_scores.sort_values("final_score", ascending=False).reset_index(drop=True)

    recommendations = []

    for idx, row in df_scores.head(4).iterrows():
        if row["n_freq"] > 0.7 and row["n_rec"] > 0.8:
            reason = "Sering digunakan dan baru saja diakses"
        elif row["n_freq"] > 0.7:
            reason = "Sering digunakan"
        elif row["n_rec"] > 0.8:
            reason = "Baru saja diakses"
        else:
            reason = "Rekomendasi untukmu"

        recommendations.append({
            "rank": idx + 1,
            "feature_id": row["fitur"],
            "menu": row["fitur"],
            "score": round(float(row["final_score"]), 4),
            "reason": reason
        })

    return {
        "ab_test_group": "A/B_Test_Grup_B_Personalisasi",
        "recommendations": recommendations,
        "explanation": {
            "summary": "Homepage dipersonalisasi berdasarkan frekuensi penggunaan fitur dan waktu akses terakhir.",
            "method": "KMeans clustering + Frequency Recency Ranking",
            "alpha": ALPHA,
            "beta": BETA
        }
    }


def process_user(user_id: int):
    user_data = df[df["user_id"] == user_id]

    if user_data.empty:
        raise HTTPException(
            status_code=404,
            detail=f"User dengan user_id {user_id} tidak ditemukan"
        )

    user_row = user_data.iloc[0]
    recommendation_result = calculate_recommendation(user_row)

    return {
        "success": True,
        "user_id": int(user_row["user_id"]),
        "persona": user_row["persona_ai"],
        "cluster_id": int(user_row["cluster_result"]),
        "consent_status": bool(user_row["consent_personalisasi"]),
        "ab_test_group": recommendation_result["ab_test_group"],
        "recommendations": recommendation_result["recommendations"],
        "dynamic_nav": [
            {
                "menu": item["menu"],
                "info": item["reason"]
            }
            for item in recommendation_result["recommendations"]
        ],
        "explanation": recommendation_result["explanation"]
    }


@app.get("/")
def root():
    return {
        "message": "ML Recommendation Service is running",
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "ml-recommendation-service",
        "total_users": len(df),
        "features": FITUR_LIST
    }


@app.post("/ml/process/{user_id}")
def ml_process_user(user_id: int):
    return process_user(user_id)


@app.post("/ml/process/batch")
def ml_process_batch(request: BatchRequest):
    results = []

    for user_id in request.user_ids:
        try:
            result = process_user(user_id)
            results.append(result)
        except HTTPException:
            results.append({
                "success": False,
                "user_id": user_id,
                "error": "User tidak ditemukan"
            })

    return {
        "success": True,
        "total": len(results),
        "results": results
    }


@app.get("/segments/distribution")
def get_segment_distribution():
    distribution = df["persona_ai"].value_counts().to_dict()

    return {
        "success": True,
        "distribution": distribution
    }


@app.get("/clusters/distribution")
def get_cluster_distribution():
    distribution = df["cluster_result"].value_counts().to_dict()

    return {
        "success": True,
        "distribution": {
            str(key): int(value)
            for key, value in distribution.items()
        }
    }
