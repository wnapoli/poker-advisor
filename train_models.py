import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

df = pd.read_csv("poker_hands.csv")

def card_features(card_int):
    rank = (card_int >> 8) & 0xF
    suit = (card_int >> 12) & 0xF
    return rank, suit

def extract_features(row, street):
    feats = {}
    for col in ["hole1", "hole2"]:
        r, s = card_features(int(row[col]))
        feats[f"{col}_rank"] = r
        feats[f"{col}_suit"] = s
    if street != "preflop":
        for col in ["flop1", "flop2", "flop3"]:
            r, s = card_features(int(row[col]))
            feats[f"{col}_rank"] = r
            feats[f"{col}_suit"] = s
    if street in ["turn", "river"]:
        r, s = card_features(int(row["turn"]))
        feats["turn_rank"] = r
        feats["turn_suit"] = s
    if street == "river":
        r, s = card_features(int(row["river"]))
        feats["river_rank"] = r
        feats["river_suit"] = s
    feats["strength"] = row["strength"]
    return feats

le = LabelEncoder()
df["label"] = le.fit_transform(df["action"])

for street in ["preflop", "flop", "turn", "river"]:
    print(f"Training {street} model...")
    subset = df[df["street"] == "preflop"] if street == "preflop" else df[df["street"] == "postflop"]
    X = pd.DataFrame([extract_features(row, street) for _, row in subset.iterrows()])
    y = subset["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{street} accuracy: {acc:.2%}")
    with open(f"{street}_model.pkl", "wb") as f:
        pickle.dump(model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("All models saved!")