[![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0969da?style=for-the-badge)](./README.zh-CN.md)

# Attention Lab

Attention Lab teaches Transformers through small interactive experiments. Follow the architecture, math, tensor shapes, and data flow one step at a time. JavaScript and the web interface make the calculations visible so you can check them yourself.

## Run locally

Use Node.js 24 or later. This phase was developed and checked with Node.js 24.19.0. No npm packages, frameworks, or build tools are required.

Clone the repository and run this command from its root.

```text
git clone https://github.com/ShizukuWhite/attention-lab.git
cd attention-lab
node server.mjs
```

Open <http://127.0.0.1:3000>. On Windows, you can also double-click `start.cmd`. It checks PATH and then the current user's cached Codex Node.js runtime. If neither is available, it explains how to install Node.js 24 or add `node` to PATH. Errors stay visible until you press a key. The server binds only to loopback on port 3000 and serves only the static files the page needs. Press `Ctrl+C` to stop it. If you see `EADDRINUSE`, stop the previous server in its window before restarting.

Run the tests from the same directory.

```text
node --test
```

The repository root is already `attention-lab/`. The Node commands above work directly. You can also use the `start` and `test` scripts in `package.json`.

## Phases 1–6 · Tokens, embeddings, Q/K/V, and scaled dot-product attention

Enter text and click **Analyze** to see the tokens, sequence length `N`, shape `[N]`, and positions. Select a token to inspect its text, zero-based index, one-based ordinal, Unicode code point count, and vector. The vectors form matrix `X` in sequence order. Phase 3 lets you pick two vectors and trace products, running sums, and the dot product. Phase 4 projects `X` into `Q`, `K`, and `V`. Phase 5 shows all raw scores `S = QKᵀ`. Phase 6 uses the same `S` and `V` to show scaled scores, row-wise softmax weights `A`, and output `O = AV`. Editing the input leaves the current snapshot intact until you click **Analyze** again.

### Phase 1 · Whitespace tokenization

Each run of non-whitespace characters is one token. Spaces, tabs, and newlines separate tokens. Case and punctuation stay intact.

| Input | Tokens |
| --- | --- |
| `I love my gecko` | `I` · `love` · `my` · `gecko` |
| `hello, world!` | `hello,` · `world!` |
| `我喜欢壁虎` | `我喜欢壁虎` |
| `我 喜欢 壁虎` | `我` · `喜欢` · `壁虎` |

Language models often use subword tokenizers and learned vocabularies, so their splits can differ. This lab does not generate model token IDs.

`Sequence Length N` counts positions. The shape `[N]` describes a sequence of symbols. Phase 2 introduces the numeric matrix `X`. In `love love`, the two occurrences occupy indices 0 and 1, or the first and second positions.

### Phase 2 · Handcrafted embeddings

Look up each token in this fixed table of three-component vectors.

| Token | Assigned vector |
| --- | --- |
| `I` | `[0.2, 0.7, 0.1]` |
| `love` | `[0.8, 0.3, 0.4]` |
| `my` | `[0.4, 0.6, 0.2]` |
| `gecko` | `[0.7, 0.9, 0.5]` |

Lookup is case-sensitive and preserves punctuation. The table recognizes `I`, while `i` and `love!` receive the labeled placeholder `[0, 0, 0]`. Sharing a placeholder says nothing about meaning. The four known vectors are also handmade. Their components have no assigned meanings such as sentiment or animal type.

### Phase 3 · Vectors and dot products

Select A and B to see each token's position, embedding, shape, and source. Multiply corresponding components and sum the products. Like signs contribute positively and opposite signs negatively. The result measures numerical alignment and depends on vector lengths. These teaching vectors are untrained, so the result cannot estimate semantic similarity as a probability.

The dot product is defined as follows.

```text
a · b = Σ a[i] × b[i]
```

The default pair is `I` and `gecko`.

```text
0.2 × 0.7 + 0.7 × 0.9 + 0.1 × 0.5
= 0.14 + 0.63 + 0.05
= 0.82
```

Each step shows a product and a running total. Two vectors of shape `[3]` yield three products of shape `[3]`. Summing them gives a scalar of shape `[]`. This denotes a number with no axes.

The core loop visits each component.

```js
let sum = 0;
for (let i = 0; i < a.length; i += 1) {
  sum += a[i] * b[i];
}
```

Multiplication gives each contribution and the loop accumulates it in `sum`. For example, `love · gecko = 1.03`. Dot products can exceed 1. The display rounds to at most six decimal places while calculations retain full precision.

A zero result involving an unknown token comes from its placeholder. It tells you nothing about whether the words are related or identical in meaning. The display identifies the vector source.

### Phase 4 · Q, K, and V projections

Multiply the same embedding matrix `X` by three weight matrices. A query `Q` looks for matching keys `K`. Values `V` hold the content to combine. Phase 4 displays these projections, Phase 5 scores queries against keys, and Phase 6 combines values using softmax weights.

The lab uses small fixed, untrained matrices without bias.

| Matrix | Shape | Weights |
| --- | --- | --- |
| `Wq` | `[3, 2]` | `[[1, 0], [0, 1], [1, -1]]` |
| `Wk` | `[3, 2]` | `[[1, 1], [1, -1], [-1, 0]]` |
| `Wv` | `[3, 2]` | `[[1, -1], [1, 1], [0, 1]]` |

Every token row shares the same weights.

```text
Q = XWq
K = XWk
V = XWv
```

To compute `Y[i, j]`, take the dot product of row `i` of `X` and column `j` of `W`.

```text
Y[i, j] = Σ X[i, t] × W[t, j]
```

Sum products over the shared index `t`. For the default sentence, `X` has shape `[4, 3]` and each weight has shape `[3, 2]`. Summing over three components leaves four token rows and two columns in each of `Q`, `K`, and `V`, all shaped `[4, 2]`. Here `d_model = 3`, `d_k = 2`, and `d_v = 2`. In general, `d_v` can differ from `d_k`. Equal widths keep this example simple.

Check the default values by hand.

```text
Q[0, 0] = 0.2 × 1 + 0.7 × 0 + 0.1 × 1 = 0.3
K[0, 1] = 0.2 × 1 + 0.7 × (-1) + 0.1 × 0 = -0.5
```

The negative contribution in `K[0, 1]` comes from weight `-1`. It carries no probabilistic or emotional meaning. The same rule gives `V` from `X` and `Wv`. The display removes trailing zeros and shows up to six decimal places while retaining full internal precision.

### Phase 5 · Raw attention scores

Take a dot product for every query and key position pair.

```text
S = QKᵀ
S[i, j] = qᵢ · kⱼ = Σₜ Q[i, t] × K[j, t]
```

In self-attention, each of the N queries pairs with each of the N keys. Both `Q` and `K` have shape `[N, 2]`. Transposing gives `Kᵀ` of shape `[2, N]`, so `S` has shape `[N, N]`. Summing over component `t` leaves query rows and key columns. The pairing in `S[i,j]` is directional and generally asymmetric.

Transposition swaps the axes while preserving values, so `K[j,t] = Kᵀ[t,j]`. Click a score to see its Q and K rows, two products, running sum, and scalar shape `[]`. The initial selection is `S[0,3]`.

```text
S[0,3] = [0.3, 0.6] · [1.1, -0.2]
       = 0.3 × 1.1 + 0.6 × (-0.2)
       = 0.33 + (-0.12)
       = 0.21
```

The complete default score matrix is shown below.

| Query \ Key | 0 · I | 1 · love | 2 · my | 3 · gecko |
| --- | ---: | ---: | ---: | ---: |
| 0 · I | -0.06 | 0.51 | 0.12 | 0.21 |
| 1 · love | 1.01 | 0.79 | 0.98 | 1.34 |
| 2 · my | 0.28 | 0.62 | 0.40 | 0.58 |
| 3 · gecko | 0.76 | 1.04 | 0.88 | 1.24 |

Compare `S[0,1] = 0.51` with `S[1,0] = 1.01` to see the asymmetry. Raw scores may be negative. They represent neither probabilities nor attention weights and cannot establish semantic relationships. Unknown tokens have zero Q and K rows by construction, producing a zero row and column in S. Phase 6 adds scaling, softmax, and the weighted sum of V.

### Phase 6：Scaled Dot-Product Attention

Wider queries and keys tend to increase the typical scale of dot products. Dividing by `√d_k` moderates that growth. Here `d_k = Q.shape[1] = 2`, giving `√2 ≈ 1.414214`. The factor depends on vector width and is independent of token count `N`.

```text
scaled = S / √d_k
A = softmax_rows(scaled)
O = A V
```

Apply softmax across all key positions separately for each query row.

```text
A[i,j] = exp(z[i,j] − m[i]) / Σₖ exp(z[i,k] − m[i])
z = S / √d_k
m[i] = max(z[i,:])
```

`A[i,j]` is the weight query `i` assigns to key `j`. Each row sums to approximately 1. Only the normalized values are weights. Subtracting the row maximum `m[i]` before exponentiation improves numerical stability without changing softmax.

Each output `O[i,c]` is the dot product of a weight row and a value column.

```text
O[i,c] = Σⱼ A[i,j] × V[j,c]
```

O combines projected V vectors. Its components can be negative and its rows need not sum to 1. Check the first default row against `A ≈ [0.206506, 0.309012, 0.234536, 0.249947]` and `O[0,:] ≈ [1.160219, 0.361779]`. Only the display rounds to six decimal places. Calculations and traces retain full precision.

Select a query to the left of A to change the softmax row and output trace while keeping the output component. Click an O cell to select both. Phase 6 selections are independent of earlier phases. For each key, the trace lists its source, exponential, weight, contribution to `A[i,:] × V[:,c]`, and running sum. The value column comes from `V = XWv`.

An unknown query has all-zero scores, giving uniform weights. Known values can still make its output nonzero. An unknown key with score zero may receive positive weight, but its zero V vector contributes nothing. Repeated tokens keep distinct positions.

### Try it yourself

1. Keep `I love my gecko`. Follow the three products and running totals to verify `I · gecko = 0.82`.
2. Set A to `love` and keep B at `gecko`. The result is `1.03`, greater than 1. Select one position twice to try a self-dot product such as `love · love = 0.89`.
3. In Phase 4, select `Q[0, 0]`. Multiply row 0 of `X` by column 0 of `Wq` to get `0.3`. Select `K[0, 1]` and trace how the negative weight contributes to `-0.5`.
4. Analyze `love love`. Select the two occurrences. Identical vectors still occupy indices 0 and 1 and separate Q/K/V rows. Try `i love!`, Chinese text, one token, and whitespace. Look for placeholder sources, a single self-dot product, and empty projections shaped `[0, 2]`.
5. Verify that the two products for the default `S[0,3]` sum to `0.21`. Compare `S[0,1]` and `S[1,0]`. Use `love love` for a complete 2×2 matrix, then `I mystery`, `I`, and whitespace for zero rows and columns, a 1×1 matrix, and empty shapes.
6. Inspect scaled scores, A, and O. Select a query beside A to check the row maximum, exponential denominator, and weight sum near 1. Choose an O cell and trace the weighted V column. Recall that `d_k=2` counts Q columns even though the sequence has four positions.
7. Analyze `I mystery`. The unknown query has uniform weights and typically nonzero output. Select the known query and see how the unknown key can receive positive weight while contributing zero. Try `love love`, then whitespace, then any nonempty sequence.

Typing leaves tokens, embeddings, dot products, Q/K/V, Kᵀ, S, scaled scores, A, and O unchanged until **Analyze** refreshes them together. Token details, the two Phase 3 selectors, Phase 4 and 5 cells, and Phase 6 row and output controls work independently. Selecting an item only updates that phase's highlights and trace.

A visible character or emoji can contain multiple Unicode code points.

### Reading the shapes

- Token sequence `[N]` counts N symbol positions.
- One embedding `[3]` has three components, so `d_model = 3`.
- Matrix `X` has shape `[N, 3]`, one row per position and one column per component. Empty input gives `[0, 3]`.
- Each of `Wq`, `Wk`, and `Wv` has shape `[3, 2]`. Multiplying `X [N, 3] × W [3, 2]` sums over three components and gives `[N, 2]`. Empty projections have shape `[0, 2]` with unchanged weights.
- In a Q/K/V cell, both the input row and weight column have shape `[3]`. Their products form `[3]` and sum to a scalar `[]`.
- A dot product returns a number with shape `[]` and no axes.
- Transposed keys have shape `Kᵀ [2, N]`. Empty input keeps two component rows and zero key columns, giving `[2, 0]`.
- Raw scores follow `Q [N, 2] × Kᵀ [2, N] → S [N, N]`. Each cell takes two `[2]` vectors to a scalar `[]`. Empty S has shape `[0, 0]` with no selectable cells.
- Scaling and weights follow `S [N, N] → scaled [N, N] → A [N, N]`. Softmax normalizes keys within each query row. Empty scaled scores and A have shape `[0, 0]` with no selectable rows.
- Output follows `A [N, N] × V [N, 2] → O [N, 2]`. Each `[N]` weight row and `[N]` value column yield a scalar `[]`. Empty O has shape `[0, 2]`.

## Project structure

```text
attention-lab/
├── index.html
├── package.json
├── README.md
├── server.mjs
├── start.cmd
├── src/
│   ├── app.js
│   ├── attention-score.js
│   ├── attention-score-view.js
│   ├── dot-product.js
│   ├── embedding.js
│   ├── matrix-multiply.js
│   ├── projection.js
│   ├── projection-view.js
│   ├── scaled-attention.js
│   ├── scaled-attention-view.js
│   ├── styles.css
│   └── tokenizer.js
└── tests/
    ├── dot-product.test.js
    ├── embedding.test.js
    ├── attention-score.test.js
    ├── matrix-multiply.test.js
    ├── projection.test.js
    ├── scaled-attention.test.js
    └── tokenizer.test.js
```

Follow the pure functions in order. They run independently of the page and network.

| Module | What to inspect |
| --- | --- |
| `src/tokenizer.js` | `analyzeText` splits on whitespace and returns text, positions, code point counts, length, and shape. |
| `src/embedding.js` | `embedTokens` looks up vectors and returns rows and matrix shape. |
| `src/dot-product.js` | `dotProductSteps` traces products and running sums. |
| `src/matrix-multiply.js` | `multiplyMatrices` tracks shapes, `transposeMatrix` preserves empty dimensions, and `matrixCellSteps` traces one row-column product. |
| `src/projection.js` | `projectQKV` applies fixed `Wq`, `Wk`, and `Wv`. |
| `src/attention-score.js` | `computeAttentionScores` combines transposition and multiplication to produce `Kᵀ` and `S`. |
| `src/scaled-attention.js` | `scaleScores` scales S, `softmaxRows` returns weights and stable traces, and `computeScaledAttention` combines these steps with multiplication by V. |

`src/projection-view.js` displays Q/K/V and cell traces. `src/attention-score-view.js` displays Kᵀ, S, and score traces. `src/scaled-attention-view.js` receives S, V, and the complete result and updates only Phase 6 highlights and traces. Analyze computes scores and scaled attention once per snapshot. Matrix clicks reuse the results.

`index.html` defines the page, `src/styles.css` handles layout, `server.mjs` serves the required static assets, and `tests/` protects the teaching rules against regressions. You can focus on the math modules first.

## Learning roadmap

Phases 1–6 are implemented. The remaining phases are planned.

1. **Phase 7 — Attention heatmap** · Explore weights by query and key position.
2. **Phase 8 — Multi-head attention** · Compare heads, concatenation, and output projection.
3. **Phase 9 — Transformer block** · Trace attention, residual connections, normalization, and feed-forward layers.
4. **Phase 10 — Position information** · Reorder sequences and compare results with positional information.
5. **Phase 11 — Masks** · Visualize padding and causal masks.
6. **Phase 12 — Transformer architecture** · Connect encoder and decoder modules and track shapes.
7. **Phase 13 — TensorFlow** · Compare a framework implementation with the manual calculations.
8. **Phase 14 — Tiny Transformer** · Observe predictions, loss, gradients, and weight updates.

Each concept follows intuition → math → shape → code. Small sequences and matrices keep intermediate values easy to check. Later experiments use framework syntax to revisit familiar ideas, assuming a focus on Transformers throughout.
