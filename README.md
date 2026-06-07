# Stock Trading Agent with DDPG

Final project for CS106 – Artificial Intelligence course.

Applies **Deep Deterministic Policy Gradient (DDPG)** to build automated stock trading agents on two markets: US (Dow 30) and Vietnam (VN30). Each agent learns a continuous buy/sell/hold policy directly from historical price data and technical indicators.

---

## Markets

| | US Market | Vietnam Market |
|---|---|---|
| Index | Dow Jones 30 | VN30 |
| Stocks | 29 stocks | 12 stocks |
| Training period | 2009-01-01 → 2020-07-01 | 2009-01-01 → 2020-07-01 |
| Testing period | 2020-07-01 → 2021-10-29 | 2020-07-01 → 2021-10-29 |
| Data source | Yahoo Finance (`yfinance`) | `vnstock3` |

---

## Model

**Algorithm:** DDPG (Deep Deterministic Policy Gradient) via Stable-Baselines3 + PyTorch

**State space:** OHLCV + technical indicators (MACD, RSI, VIX, Turbulence Index)
- US: 291 dimensions (29 stocks × 10 features + 1 balance)
- VN: 121 dimensions (12 stocks × 10 features + 1 balance)

**Action space:** Continuous — number of shares to buy/sell per stock

**Key hyperparameters:**

| Parameter | Value |
|---|---|
| Initial capital | $1,000,000 |
| Batch size | 128 |
| Replay buffer | 50,000 |
| Learning rate | 0.001 |
| Training timesteps | 50,000 |
| Transaction cost | 0.1% |
| Turbulence threshold | 70 |

---

## Results

| Metric | US (DDPG) | VN (DDPG) |
|---|---|---|
| Total return | **+502.65%** | **+251.86%** |
| Final portfolio value | $6,026,511 | $3,518,579 |
| Sharpe ratio | 0.851 | 0.921 |

Baselines compared: Mean-Variance Optimization (MVO) and buy-and-hold index.

---

## Files

```
final-project/
├── Project_US.ipynb      # US market — data, training, backtesting
├── Project_VN.ipynb      # Vietnam market — data, training, backtesting
├── VN30.csv              # VN30 index constituent data
├── agent_ddpg.zip        # Trained DDPG weights (US)
└── agent_ddpg_vn.zip     # Trained DDPG weights (VN)
```

---

## How to Run

**Install dependencies:**
```bash
pip install stable-baselines3 finrl yfinance vnstock3 pyfolio
```

**Run notebooks:**

Open `Project_US.ipynb` or `Project_VN.ipynb` in Jupyter and run all cells.

To skip training and load pretrained agents, unzip `agent_ddpg.zip` / `agent_ddpg_vn.zip` and point the notebook to the extracted path.

---

## References

- Xiong et al., *Practical Deep Reinforcement Learning Approach for Stock Trading*, NeurIPS 2018
- Liu et al., *FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading*, NeurIPS 2020
- [AI4Finance-Foundation/FinRL](https://github.com/AI4Finance-Foundation/FinRL)
