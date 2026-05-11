import pickle
import pandas as pd
from treys import Card, Evaluator

evaluator = Evaluator()

with open("flop_model.pkl", "rb") as f:
    flop_model = pickle.load(f)
with open("turn_model.pkl", "rb") as f:
    turn_model = pickle.load(f)
with open("river_model.pkl", "rb") as f:
    river_model = pickle.load(f)
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

def parse_card(s):
    return Card.new(s.strip())

def card_features(card_int):
    rank = (card_int >> 8) & 0xF
    suit = (card_int >> 12) & 0xF
    return rank, suit

def get_features(hole, flop, turn=None, river=None):
    feats = {}
    for col, card in zip(["hole1","hole2","flop1","flop2","flop3"], hole+flop):
        r, s = card_features(card)
        feats[f"{col}_rank"] = r
        feats[f"{col}_suit"] = s
    if turn:
        r, s = card_features(turn)
        feats["turn_rank"] = r
        feats["turn_suit"] = s
    if river:
        r, s = card_features(river)
        feats["river_rank"] = r
        feats["river_suit"] = s
    board = flop + ([turn] if turn else []) + ([river] if river else [])
    score = evaluator.evaluate(board, hole)
    feats["strength"] = 1 - evaluator.get_five_card_rank_percentage(score)
    return pd.DataFrame([feats])

def predict(model, feats):
    pred = model.predict(feats)[0]
    proba = model.predict_proba(feats)[0]
    action = le.inverse_transform([pred])[0]
    confidence = max(proba) * 100
    return action, confidence

print("=== Texas Hold'em Advisor ===")
print("Card format examples: Ah=Ace of hearts, Ks=King of spades, 2d=2 of diamonds, Tc=10 of clubs")
print()

hole = [parse_card(input("Hole card 1: ")), parse_card(input("Hole card 2: "))]
flop = [parse_card(input("Flop card 1: ")), parse_card(input("Flop card 2: ")), parse_card(input("Flop card 3: "))]

feats = get_features(hole, flop)
action, conf = predict(flop_model, feats)
print(f"\nFLOP advice: {action.upper()} (confidence: {conf:.1f}%)")

turn_input = input("\nTurn card (or press Enter to stop): ").strip()
if turn_input:
    turn = parse_card(turn_input)
    feats = get_features(hole, flop, turn)
    action, conf = predict(turn_model, feats)
    print(f"TURN advice: {action.upper()} (confidence: {conf:.1f}%)")

    river_input = input("\nRiver card (or press Enter to stop): ").strip()
    if river_input:
        river = parse_card(river_input)
        feats = get_features(hole, flop, turn, river)
        action, conf = predict(river_model, feats)
        print(f"RIVER advice: {action.upper()} (confidence: {conf:.1f}%)")