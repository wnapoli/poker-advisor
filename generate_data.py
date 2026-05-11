import pandas as pd
from treys import Card, Deck, Evaluator
import random

evaluator = Evaluator()

def preflop_equity(hole, trials=50):
    wins = 0
    for _ in range(trials):
        deck = Deck()
        # Remove hole cards from deck
        deck.cards = [c for c in deck.cards if c not in hole]
        random.shuffle(deck.cards)
        opp = deck.draw(2)
        board = deck.draw(5)
        my_score = evaluator.evaluate(board, hole)
        opp_score = evaluator.evaluate(board, opp)
        if my_score < opp_score:
            wins += 1
    return wins / trials

def generate_hands(n=50000):
    data = []
    for i in range(n):
        if i % 1000 == 0:
            print(f"Generating hand {i}/{n}...")
        deck = Deck()
        hole = deck.draw(2)
        flop = deck.draw(3)
        turn = deck.draw(1)
        river = deck.draw(1)

        board_full = flop + turn + river
        score = evaluator.evaluate(board_full, hole)
        percentile = 1 - evaluator.get_five_card_rank_percentage(score)

        # Tighter thresholds (TAG style)
        if percentile > 0.80:
            action = "raise"
        elif percentile > 0.55:
            action = "call"
        else:
            action = "fold"

        data.append({
            "street": "postflop",
            "hole1": hole[0], "hole2": hole[1],
            "flop1": flop[0], "flop2": flop[1], "flop3": flop[2],
            "turn": turn[0], "river": river[0],
            "strength": percentile,
            "action": action
        })

        # Pre-flop equity
        equity = preflop_equity(hole)
        if equity > 0.65:
            pf_action = "raise"
        elif equity > 0.50:
            pf_action = "call"
        else:
            pf_action = "fold"

        data.append({
            "street": "preflop",
            "hole1": hole[0], "hole2": hole[1],
            "flop1": 0, "flop2": 0, "flop3": 0,
            "turn": 0, "river": 0,
            "strength": equity,
            "action": pf_action
        })

    return pd.DataFrame(data)

df = generate_hands()
df.to_csv("poker_hands.csv", index=False)
print(f"Generated {len(df)} hands!")
print(df.groupby(["street","action"]).size())