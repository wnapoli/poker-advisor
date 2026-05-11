from flask import Flask, request, jsonify, render_template_string
import pickle
import pandas as pd
from treys import Card, Deck, Evaluator
import random

app = Flask(__name__)
evaluator = Evaluator()

with open("preflop_model.pkl", "rb") as f:
    preflop_model = pickle.load(f)
with open("flop_model.pkl", "rb") as f:
    flop_model = pickle.load(f)
with open("turn_model.pkl", "rb") as f:
    turn_model = pickle.load(f)
with open("river_model.pkl", "rb") as f:
    river_model = pickle.load(f)
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

def card_features(card_int):
    rank = (card_int >> 8) & 0xF
    suit = (card_int >> 12) & 0xF
    return rank, suit

def preflop_equity(hole, trials=100):
    wins = 0
    for _ in range(trials):
        deck = Deck()
        deck.cards = [c for c in deck.cards if c not in hole]
        random.shuffle(deck.cards)
        opp = deck.draw(2)
        board = deck.draw(5)
        my_score = evaluator.evaluate(board, hole)
        opp_score = evaluator.evaluate(board, opp)
        if my_score < opp_score:
            wins += 1
    return wins / trials

def get_features(hole, street, flop=None, turn=None, river=None):
    feats = {}
    for col, card in zip(["hole1", "hole2"], hole):
        r, s = card_features(card)
        feats[f"{col}_rank"] = r
        feats[f"{col}_suit"] = s
    if street != "preflop" and flop:
        for col, card in zip(["flop1", "flop2", "flop3"], flop):
            r, s = card_features(card)
            feats[f"{col}_rank"] = r
            feats[f"{col}_suit"] = s
    if street in ["turn", "river"] and turn:
        r, s = card_features(turn)
        feats["turn_rank"] = r
        feats["turn_suit"] = s
    if street == "river" and river:
        r, s = card_features(river)
        feats["river_rank"] = r
        feats["river_suit"] = s
    return feats

def get_win_equity(hole, flop=None, turn=None, river=None, trials=200):
    wins = 0
    board_known = []
    if flop: board_known += flop
    if turn: board_known += [turn]
    if river: board_known += [river]
    for _ in range(trials):
        deck = Deck()
        deck.cards = [c for c in deck.cards if c not in hole and c not in board_known]
        random.shuffle(deck.cards)
        opp = deck.draw(2)
        needed = 5 - len(board_known)
        extra = deck.draw(needed) if needed > 0 else []
        board = board_known + extra
        my_score = evaluator.evaluate(board, hole)
        opp_score = evaluator.evaluate(board, opp)
        if my_score < opp_score:
            wins += 1
    return round((wins / trials) * 100, 1)

def predict(model, feats, strength):
    df = pd.DataFrame([feats])
    df["strength"] = strength
    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0]
    action = le.inverse_transform([pred])[0]
    confidence = float(max(proba) * 100)
    return action, confidence

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Poker Advisor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #076324; font-family: Arial, sans-serif; min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 20px; }
  .container { background: #054d1b; border-radius: 20px; padding: 40px; width: 620px; box-shadow: 0 10px 40px rgba(0,0,0,0.5); }
  h1 { color: #f0c040; text-align: center; font-size: 28px; margin-bottom: 30px; letter-spacing: 2px; }
  .section { margin-bottom: 24px; }
  .section label { color: #aed6a0; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; display: block; margin-bottom: 8px; }
  .cards-row { display: flex; gap: 10px; }
  input[type=text] { width: 70px; padding: 12px; border-radius: 8px; border: 2px solid #2a7a3b; background: #fff; font-size: 20px; text-align: center; font-weight: bold; color: #111; }
  input[type=text]:focus { outline: none; border-color: #f0c040; }
  button { width: 100%; padding: 16px; background: #f0c040; color: #111; font-size: 18px; font-weight: bold; border: none; border-radius: 10px; cursor: pointer; margin-top: 10px; letter-spacing: 1px; }
  button:hover { background: #ffd700; }
  .hint { color: #6aaa7a; font-size: 12px; margin-top: 6px; }
  .results { margin-top: 24px; display: none; }
  .street-card { border-radius: 12px; padding: 16px 20px; margin-bottom: 10px; }
  .street-card.fold { background: #c0392b; }
  .street-card.call { background: #2980b9; }
  .street-card.raise { background: #27ae60; }
  .street-card .top { display: flex; justify-content: space-between; align-items: center; }
  .street-card .street-name { color: rgba(255,255,255,0.8); font-size: 13px; text-transform: uppercase; letter-spacing: 1px; }
  .street-card .action { color: white; font-size: 28px; font-weight: bold; letter-spacing: 2px; }
  .street-card .stats { display: flex; gap: 20px; margin-top: 10px; }
  .stat { background: rgba(0,0,0,0.2); border-radius: 8px; padding: 8px 14px; text-align: center; }
  .stat .val { color: white; font-size: 20px; font-weight: bold; }
  .stat .lbl { color: rgba(255,255,255,0.7); font-size: 11px; text-transform: uppercase; margin-top: 2px; }
  .loading { color: #f0c040; text-align: center; margin-top: 20px; display: none; font-size: 16px; }
</style>
</head>
<body>
<div class="container">
  <h1>🃏 Poker Advisor</h1>
  <div class="section">
    <label>Your Hole Cards</label>
    <div class="cards-row">
      <input type="text" id="h1" placeholder="Ah" maxlength="2">
      <input type="text" id="h2" placeholder="Ks" maxlength="2">
    </div>
    <div class="hint">Ranks: A K Q J T 9-2 | Suits: h s d c</div>
  </div>
  <div class="section">
    <label>Flop <span class="hint">(optional)</span></label>
    <div class="cards-row">
      <input type="text" id="f1" placeholder="Qd" maxlength="2">
      <input type="text" id="f2" placeholder="Jc" maxlength="2">
      <input type="text" id="f3" placeholder="2h" maxlength="2">
    </div>
  </div>
  <div class="section">
    <label>Turn <span class="hint">(optional)</span></label>
    <div class="cards-row">
      <input type="text" id="t1" placeholder="9s" maxlength="2">
    </div>
  </div>
  <div class="section">
    <label>River <span class="hint">(optional)</span></label>
    <div class="cards-row">
      <input type="text" id="r1" placeholder="3d" maxlength="2">
    </div>
  </div>
  <button onclick="getAdvice()">GET ADVICE</button>
  <div class="loading" id="loading">⏳ Calculating odds...</div>
  <div class="results" id="results"></div>
</div>
<script>
async function getAdvice() {
  const data = {
    hole: [document.getElementById('h1').value.trim(), document.getElementById('h2').value.trim()],
    flop: [document.getElementById('f1').value.trim(), document.getElementById('f2').value.trim(), document.getElementById('f3').value.trim()],
    turn: document.getElementById('t1').value.trim(),
    river: document.getElementById('r1').value.trim()
  };
  document.getElementById('loading').style.display = 'block';
  document.getElementById('results').style.display = 'none';
  const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(data)});
  const result = await res.json();
  document.getElementById('loading').style.display = 'none';
  if (result.error) { alert('Error: ' + result.error); return; }
  let html = '';
  for (const [street, info] of Object.entries(result)) {
    html += `
      <div class="street-card ${info.action}">
        <div class="top">
          <span class="street-name">${street.toUpperCase()}</span>
          <span class="action">${info.action.toUpperCase()}</span>
        </div>
        <div class="stats">
          <div class="stat"><div class="val">${info.win_equity}%</div><div class="lbl">Win Equity</div></div>
          <div class="stat"><div class="val">${info.confidence.toFixed(1)}%</div><div class="lbl">Confidence</div></div>
        </div>
      </div>`;
  }
  document.getElementById('results').innerHTML = html;
  document.getElementById('results').style.display = 'block';
}
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/predict', methods=['POST'])
def predict_route():
    try:
        data = request.json
        hole = [Card.new(c) for c in data['hole']]
        results = {}

        # Pre-flop
        equity = preflop_equity(hole)
        feats = get_features(hole, "preflop")
        action, conf = predict(preflop_model, feats, equity)
        results['pre-flop'] = {'action': action, 'confidence': conf, 'win_equity': round(equity * 100, 1)}

        # Flop
        if all(data['flop']):
            flop = [Card.new(c) for c in data['flop']]
            board_score = evaluator.evaluate(flop, hole)
            strength = float(1 - evaluator.get_five_card_rank_percentage(board_score))
            feats = get_features(hole, "flop", flop=flop)
            action, conf = predict(flop_model, feats, strength)
            win_eq = get_win_equity(hole, flop=flop)
            results['flop'] = {'action': action, 'confidence': conf, 'win_equity': win_eq}

            # Turn
            if data['turn']:
                turn = Card.new(data['turn'])
                board_score = evaluator.evaluate(flop + [turn], hole)
                strength = float(1 - evaluator.get_five_card_rank_percentage(board_score))
                feats = get_features(hole, "turn", flop=flop, turn=turn)
                action, conf = predict(turn_model, feats, strength)
                win_eq = get_win_equity(hole, flop=flop, turn=turn)
                results['turn'] = {'action': action, 'confidence': conf, 'win_equity': win_eq}

                # River
                if data['river']:
                    river = Card.new(data['river'])
                    board_score = evaluator.evaluate(flop + [turn, river], hole)
                    strength = float(1 - evaluator.get_five_card_rank_percentage(board_score))
                    feats = get_features(hole, "river", flop=flop, turn=turn, river=river)
                    action, conf = predict(river_model, feats, strength)
                    win_eq = get_win_equity(hole, flop=flop, turn=turn, river=river)
                    results['river'] = {'action': action, 'confidence': conf, 'win_equity': win_eq}

        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)