# Dependencies Beyond Tables

## Title

***Predicates for Non-Tabular Attributes: Discovering Multivariate Dependencies Across Text, Images and Tables in Data Lakes***

Shorter alternative: *Composing Multimodal Data Lakes through Predicate Spaces*.

## Abstract

Data lakes increasingly store more than numbers and categories: product descriptions, clinical notes, listing photos, scanned documents and precomputed vector embeddings sit next to tabular attributes. Discovery systems already use embeddings to decide which tables can be combined, but nothing tells us which of these attributes actually carry information about each other. Does the listing photo say anything about the price once the number of rooms is known? Does a free-text description merely repeat three tabular columns, or add something new? Is an image column unrelated to everything else, and therefore noise? Answering these questions is the data composition problem of DIADA, extended to attributes that cannot be counted.

DIADA already contains the key idea. It never tests attributes directly: it maps each attribute to a set of binary predicates and tests whether predicates from different attributes are independent. Any violation proves that the attributes are dependent (Proposition 1 of the paper), whatever their type. Table 2 of the paper sketches predicates for images and text, for example `is person?` on single tuples or `∼Embedding` on pairs of tuples, but leaves them to future work. This thesis turns that sketch into a method.

The work has three parts. The first is **predicate generation**: how to build predicates for a non-tabular attribute that are cheap, comparable across attributes and sensitive to dependence. Three families are natural:
- *similarity predicates on pairs of tuples*, such as `cos(e(t₁.X), e(t₂.X)) ≥ τ`, where τ is set at a quantile of the pair-similarity distribution, so that the predicate's probability is known and several quantiles form an ordered family;
- *semantic predicates on single tuples*, such as `t.Photo shows a pool`, proposed by an LLM or VLM from a sample of the column and evaluated with semantic operators;
- *cluster predicates*, such as `t.X ∈ cluster k`, which turn embeddings into discrete values.

The second part is the **statistics**: when each family preserves the soundness of the test, how much dependence it loses, and how the resulting test relates to kernel independence measures (HSIC, distance correlation), which also compare pairs of observations through similarities. The third part is **lake-scale evaluation**: planted benchmarks with a known ground truth, real multimodal tables, and a comparison with kernel tests, mutual information estimators and naive baselines such as serializing everything to text.

The result is DIADA's output with new kinds of nodes: a dependency graph and composition in which a `description` or `photo` column is linked to the tabular attributes it informs, grouped with them into relations, or isolated as noise. Semantic predicates can also explain an edge, for example "photos showing a pool co-occur with prices above the median". This serves multimodal feature selection without a target, detection of redundant modalities (text that restates the table), filtering of unrelated unstructured columns before training, and organizing lakes that mix documents and tables.

The central hypothesis is that existence of dependence, unlike its strength, can be certified for non-tabular attributes at lake scale. Pair predicates only need one similarity computation per sampled pair, independently of the number of rows and of the embedding dimension. They also prove that a dependence exists without estimating how large it is. That second property matters because mutual information between high-dimensional variables cannot be reliably certified from samples.

Expected contributions are (1) a taxonomy of predicate families for non-tabular attributes, with conditions under which each preserves soundness (for example, the embedding must depend only on the attribute's own value, not on the serialized row); (2) a calibration method for similarity predicates, and an analysis of their power and of their relation to HSIC-style tests; (3) an extension of DIADA to multimodal lakes, evaluated on planted and real benchmarks against kernel and information-theoretic baselines; and (4) open code, benchmarks and predicate generators.

**MSc vs PhD**: The MSc thesis would ask a specific question for one modality, preferably text: can similarity predicates on pairs of tuples detect the dependencies between a text column and tabular attributes, and how do they compare with a kernel independence test? It would cover the calibration of thresholds, a planted benchmark in which text is generated from known attributes, and one real table. The PhD would turn this into a systematic study of predicate generation for non-tabular data: the families above and their soundness and power, LLM-generated semantic predicates and their cost, several modalities (text, images, embeddings stored as columns), conditional tests through cluster predicates (what a split of a multimodal relation can and cannot certify), and lake-scale composition and explanation of dependencies.

## Related Papers

- [DIADA](https://github.com/dtak-upc/DIADA), Maynou et al., under submission to PVLDB. The predicate abstraction, the soundness of the test (Proposition 1) and Table 2 with non-tabular predicates, explicitly left to future work. The starting point of the thesis.
- [Kernel-based Tests for Joint Independence (dHSIC)](https://arxiv.org/abs/1603.00285), Pfister, Bühlmann, Schölkopf and Peters, JRSS-B 2018. A test of joint independence of any number of variables of any type, through kernels. The main statistical baseline: exact for characteristic kernels, but quadratic in the number of rows and run on a fixed set of variables, not on a lake.
- [Semantic Operators (LOTUS)](https://arxiv.org/abs/2407.11418), Patel et al., PVLDB 2025. LLM-based filters, joins and rankings over tables with text, with accuracy guarantees against a reference implementation. The machinery for evaluating semantic predicates on single tuples, and a source of cost-reduction techniques.
- [Benchmarking Multimodal AutoML for Tabular Data with Text Fields](https://arxiv.org/abs/2111.02705), Shi, Mueller, Erickson, Li and Smola, NeurIPS 2021 Datasets and Benchmarks. 18 real tables with 1 to 28 text columns. A candidate source of real evaluation data.

## Required background

The thesis sits at the intersection of data management, statistics and machine learning. The bulk of the work will be designing predicate families, analysing them statistically, and integrating them in DIADA at scale. Thus, **mandatory** requirements are:

- Basic understanding of probability and statistics: independence, hypothesis testing, sampling.
- Basic knowledge of Python data tooling (NumPy, pandas) and of using pre-trained embedding models (e.g., sentence-transformers, CLIP).
- Familiarity with how embeddings represent text and images, and with similarity measures between them.

**Optional** requirements:

- Familiarity with data discovery and data lakes.
- Knowledge of kernel methods (HSIC, distance correlation) or information theory (mutual information, total correlation).
- Experience with LLM or VLM APIs, for the semantic predicates.

## Potential Supervisors

- Marc (others to confirm)

&nbsp;
