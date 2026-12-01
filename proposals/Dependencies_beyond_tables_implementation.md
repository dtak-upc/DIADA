# Dependencies Beyond Tables: Implementation Ideas

Companion to the proposal *Dependencies Beyond Tables*. These are starting points to discuss with the student, not a fixed plan.

## The picture in one paragraph

DIADA does not need to understand an image or a text. It only needs, for each attribute, a few yes/no questions it can ask about rows (or pairs of rows), and the frequencies of the answers. Everything after that (sampling pairs, counting patterns, the Beta tests, the graph and the composition) stays as it is. So a non-tabular attribute becomes usable as soon as we can turn it into predicates. The whole thesis is about **how to build those predicates** and **what the resulting dependencies mean**.

```
photo / description column
        |
        |  1. encode once per row (e.g. CLIP for images, a sentence model for text)
        v
  n x d embedding matrix
        |
        |  2. build predicates  <-- the new part
        v
  pair predicates (sim >= tau), cluster ids, or yes/no answers
        |
        |  3. DIADA, unchanged: sample pairs, count patterns, test independence
        v
  dependency graph with text/image nodes  ->  composition
```

## Where it plugs into the code

In the current engine (`src/diada/core/LIMA/lima.py`), a predicate is a pair `(column, operator)`:

- `Dataset.predicates()` lists them: `EQ, NE` for categorical columns, `EQ, NE, GT, LE, LT, GE` for numeric ones.
- `holds(values, op, xs, ys)` evaluates one predicate on a batch of sampled pairs of rows `(xs[i], ys[i])`.

A new column kind, say `EMBEDDING`, only needs:

1. its values: an `n x d` matrix of normalized embeddings, computed once;
2. its operators: for example `SIM_q` ("the pair is among the q most similar pairs") and its complement;
3. a branch in `holds`: `(E[xs] * E[ys]).sum(1) >= tau_q`, one dot product per sampled pair.

Sampling, pattern search and the tests do not change. The cost per pair is one dot product of length d, and pairs are sampled, so the cost does not grow with the number of rows.

## A worked example with numbers

A toy table of 2,000 houses. `rooms` takes values 1 to 5. `description` is a 64-dimensional vector that depends on `rooms` plus a lot of noise; it stands in for the embedding of a text that mentions the number of rooms (simulated, no real model). `noise` is an unrelated categorical column. We sample 20,000 pairs of rows and set τ so that 20% of pairs count as similar (q = 0.2):

| Predicate pair | p(first) | p(second) | p(both) | Product if independent | p(second given similar) |
|---|---:|---:|---:|---:|---:|
| description similar, rooms equal | 0.200 | 0.197 | **0.126** | 0.039 | **0.63** |
| description similar, noise equal | 0.200 | 0.198 | 0.041 | 0.040 | 0.20 |

For `rooms`, the joint probability is about 3 times the product: the descriptions of two houses that look alike usually have the same number of rooms (63% against 20% at random). DIADA's test would mark `description ~ rooms`. For `noise`, the joint equals the product, and no edge is created. With q = 0.5, the effect for `rooms` is weaker (0.182 against 0.098), which already shows that the choice of τ matters.

## Predicate families to try

| Family | How it is built | Code changes | Strengths | Weaknesses |
|---|---|---|---|---|
| **A. Cluster ids** | k-means (k = 10 to 50) on the embeddings; the cluster id becomes a categorical column | **None**: DIADA treats it as any categorical column | Easiest first experiment; gives discrete values, so CF3 (conditional tests) becomes possible | Depends on k; a dependence spread within clusters is lost |
| **B. Similarity on pairs** | `sim(e(x), e(y)) >= tau_q`, with tau_q a quantile of the sampled pair similarities (q = 0.1, 0.3, ...) | New column kind and operators | No discretization; cheap; nested quantiles form an ordered family, like `GT/LE` for numbers | Only "close or not": cannot say *in what* they are close |
| **C. Semantic questions** | An LLM looks at ~30 values and proposes 5 to 10 yes/no questions ("does the photo show a pool?"); each is answered on a sample of rows; each answer is a binary column | None in the engine; a generation step before it | Interpretable: explains *what* links the attribute to others | One model call per row and question; questions may be biased or redundant |
| **D. Projections (baseline)** | Top principal components of the embeddings as numeric columns | None | Simple baseline | Components are entangled; many columns for one attribute |

A sensible order for a student: A first (no code), then B (the core contribution), then C (the interpretability layer), with D as a baseline.

## Soundness checklist

Proposition 1 holds only if each predicate depends on the attribute alone. In practice:

- **The encoder sees only the value.** Never embed a serialized row ("rooms: 3, description: ..."): the embedding would carry other columns and create false dependencies.
- **The encoder is fixed.** No fine-tuning on this table, and above all not with another column as label.
- **Missing values are handled explicitly.** An empty text should not become "similar to all empty texts" by accident; treat it as its own value or exclude it.
- **One-to-many joins are pre-aggregated,** as in the paper: several images per listing must become one value per row (e.g. the mean embedding) before mining.
- **Thresholds are set without looking at other columns.** τ_q comes only from the attribute's own pair similarities.

## Milestones (MSc scale)

1. **Planted text benchmark.** Take a real table (e.g. house sales) and generate a `description` column from known attributes with templates or an LLM, for example by mentioning the number of rooms with probability p and the view with probability p'. Add an unrelated text column (random descriptions from another table) as noise. Ground truth: which attributes each text depends on, and how strongly.
2. **Cluster predicates (family A).** Embed, cluster, run DIADA unchanged. First results with zero engine work.
3. **Similarity predicates (family B).** Add the column kind to the engine, calibrate τ, compare q values.
4. **Baselines.** On the same column pairs: HSIC with random features, distance correlation, and "serialize to text then bucket" approaches. Compare detection and time.
5. **One real table.** A table with text fields from the multimodal AutoML benchmark (Shi et al., 2021). With no ground truth, evaluate by inspection and downstream: does keeping the text columns DIADA links to a target improve a model, and do the ones it isolates add nothing?

Metrics:
- detection rate as the planted signal weakens (power curve);
- false links to the noise text;
- time against rows and embedding size;
- stability across seeds.

## What the output looks like

The usual DIADA graph, with new nodes. For a housing lake, for example: `description ~ rooms`, `description ~ view`, `photo ~ condition`, and an isolated `agent_notes` column. The composition places `description` and `photo` in the relation with the attributes they inform, and `agent_notes` in the leftover relation. With family C, an edge can be read as "photos where the answer to 'is there a pool?' is yes co-occur with prices above the median".

## Open questions to give the student

- **Choosing τ:** one quantile, several nested ones, or adapted per column? How does the choice affect power?
- **What similarity sees:** in the toy example, pairs with similar descriptions also have closer areas (26% of similar pairs against 15% overall), although area was never put in the text. Similarity picks up everything correlated with what it encodes. Is that a feature or a problem?
- **Multivariate patterns:** does `description similar AND rooms equal` say more about `price` than each alone? This is where DIADA differs from pairwise kernel tests.
- **Which encoder:** a generic sentence model, a domain model, or CLIP? Does the answer change which dependencies are found?
- **Hubness:** in high dimensions some vectors are close to many others, which skews pair similarities. Does that create false patterns?
- **Trivial dependencies:** an embedding may encode the length of a text, which can correlate with price for dull reasons. How do we tell a meaningful edge from a superficial one? Family C may help.
- **CF3:** with cluster ids, conditional tests are possible. How fine must the clusters be for a split to be trustworthy?

## Pitfalls

- Embedding a large lake takes GPU time once per value; budget for it, and cache embeddings.
- LLM questions (family C) are the expensive part: start on a sample of rows (e.g. 2,000), not the whole table.
- Keep the first benchmark small and fully controlled. Real tables come only after the planted results are understood.
