# DrunkenGPT

**[Try the browser lab](https://keyficller.github.io/DrunkenGPT/)** · [Python example](examples/ablation_demo.py)

What does a language model forget first when you weaken its attention? DrunkenGPT lets you change one part of a Transformer at a time and compare its output with a sober baseline. Try adding noise to embeddings, dropping cached tokens, or skipping layers.

## Try the five-pair challenge

Ask the model to copy five fruit–number pairs. In this run, Qwen2.5-0.5B-Instruct kept three of the five pairs at three drinks. At five drinks, it matched none.

| Drinks | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Pairs matched | 5/5 | 5/5 | 5/5 | 3/5 | 2/5 | 0/5 |

Select **EN** and choose **Attention → 1/x Sparse**. Keep the default prompt, seed **42**, and **80-token** limit, then click **Run 0–5 drinks**. Each original pair counts once, regardless of order or extra pairs. Each preset has its own [strength settings](docs/engine/drinks.js). Scores can vary with the prompt, model and seed.

- **See recorded results** shows a recorded example without downloading weights. Live inference runs in your browser and caches the default model (~942 MB) on first use.
- **Run 0–5 drinks** uses the selected preset and resets manual adjustments.
- **Randomize each run** draws one seed for all six levels. Uncheck it to reuse the displayed seed.

## Run locally

**Browser lab** · [localhost:8766](http://127.0.0.1:8766)

```bash
python3 -m http.server 8766 --bind 127.0.0.1 --directory docs
```

**PyTorch lab** · [localhost:8765](http://127.0.0.1:8765) · Requires uv and Python 3.12

```bash
uv sync --python 3.12
uv run drunken-lab
```

For a script comparing multiple presets, run `uv run python examples/ablation_demo.py`.
