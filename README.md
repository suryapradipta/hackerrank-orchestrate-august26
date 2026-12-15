# Message Notification Router

**Ranked 25 / 1,983 (top 1.3%) in HackerRank Orchestrate, August 2026**, a 24-hour AI hackathon.

An AI router for WhatsApp that decides, for every incoming message (text, image posters, voice notes), whether to
**notify** the user now, put it in a **digest**, or **mute** it. Each decision comes with a message type, a reason
from a fixed list, a calibrated confidence and the supporting history.

## Results

Scored against the 30 solved samples:

| Action accuracy | Message type | Reason exact-match | Evidence F1 | Brier score ↓ |
|---|---|---|---|---|
| **0.967** | 0.833 | 0.667 | 0.494 | 0.0480 |

- **Prompt injection:** 5 / 5 injection messages muted as scams.
- **Safety rules** are covered by 9 regression tests ([`code/evaluation/test_safety.py`](code/evaluation/test_safety.py)).
- **Ablation study** measuring what each component contributes ([`code/evaluation/ablation.py`](code/evaluation/ablation.py)).

## How it works

```
CSVs ─┐
      ├─► [A] feature engine ─► dossier ─► [B] LLM judge ─► draft ─► [C] arbiter ─► output.csv
media ┘    (pure Python)        (JSON)     (gpt-5, strict schema)    (safety wins)
```

The LLM sits between deterministic code on both sides:

- **[A] Feature engine** (pure Python) joins 12 CSVs into a per-message dossier: sender reputation, engagement,
  business trust, group context, do-not-disturb state and surface signals.
- **[B] LLM judge** reads the dossier with the message fenced as untrusted content. A strict JSON schema makes the
  reason a closed list, so the model cannot invent one.
- **[C] Arbiter** applies five deterministic safety overrides (injection, impostor business, credential harvesting,
  chain forwards, opt-outs) that no prompt change or model regression can bypass.

The full write-up (design decisions, dataset findings, ablation, determinism, output contract) is in
**[`code/README.md`](code/README.md)**.

## Run it

```bash
python3 -m pip install -r code/requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env   # gitignored
python3 code/main.py
```

See [`code/README.md`](code/README.md#2-run) for all options.

## The challenge

Starter repository, dataset and problem statement by HackerRank: [`problem_statement.md`](problem_statement.md),
original README in [`STARTER_README.md`](STARTER_README.md).

Built by [I Nyoman Surya Pradipta](https://www.linkedin.com/in/suryapradipta).
