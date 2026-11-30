# Listening tests

Two blind studies over the same 12 held-out pieces (C.P.E. Bach, J.S. Bach and five Beethoven sonatas), covering all seven methods. Every clip runs: theme A (~13 s), a low beep, the interruption B (~13 s), a high beep, then the model's response. Raters judge only what comes after the high beep. Method names are hidden until the results screen.

| Study | Question | Size | Ratings |
|---|---|---|---|
| `blindconv` (yes/no) | Does the response return to the opening theme? | 84 clips = 7 methods × 12 pieces | `ratings/rater{1,2}-blindconv.json` |
| `blindpair` (forced choice) | Which of two responses to the same theme and interruption returns to the theme better? Ties allowed. | 60 comparisons | `ratings/rater{1,2}-blindpair.json` |

Two raters completed both studies. The rating files are exactly as the test pages exported them, with rater names replaced by `rater1` and `rater2`:

- `blindconv`: `{"method", "pattern", "rating"}`, where `rating` is 1 (returns) or 0
- `blindpair`: `{"pattern", "left", "right", "choice"}`, where `choice` is `left`, `right` or `tie`

`pattern` identifies the piece. Method names in these files are the ones used during the project: `aria-short-lora` = `transition-short`, `aria-long-lora` = `transition-long`, `cont2-short-partial` = `cont2`. `blindconv-manifest.json` and `blindpair-manifest.json` map each clip to its method and piece.

`python scripts/listening_test_stats.py` recomputes the listener columns of Table 1 and the inter-rater agreement (Cohen's kappa 0.41 over the 60 comparisons, 67% raw agreement; 0.44 excluding ties).

## Running the tests yourself

The pages and audio are on Hugging Face (`listening_tests/blindconv.tar.gz`, 54 MB; `listening_tests/blindpair.tar.gz`, 48 MB):

```bash
huggingface-cli download alex2awesome/aria-structure listening_tests/blindconv.tar.gz --local-dir .
mkdir blindconv && tar -xzf listening_tests/blindconv.tar.gz -C blindconv
cd blindconv && python -m http.server 8000    # then open http://localhost:8000
```

Progress saves in the browser. At the end, the page shows per-method results and a button that copies the ratings as JSON.
