# LLM & RAG Fundamentals

Notes I wrote while building a mental model of how large language models actually work — from tokens to training to retrieval-augmented generation. Written to prove to myself that I understood the machinery, not just the API.

I build systems *around* models; I don't train them. But I wanted to understand what's happening underneath well enough to reason about it from substance rather than buzzwords — and to be able to tell the difference honestly between where these systems genuinely help and where the hype outruns the reality.

---

## Part 1: Words, tokens, vectors — the input pipeline

### Words to tokens

Computers can't process words directly. Text must be converted into numbers. The first step is **tokenization**: breaking text into small pieces called **tokens**.

Tokens are not words. They are subword pieces. Common short words stay whole (`cat` = one token). Rare or long words get split (`unbelievable` = `un` + `believ` + `able` = three tokens). A rough rule: one token is about four characters of English text.

Each model family has its own frozen **vocabulary** of roughly 100,000–200,000 tokens. Anthropic built one for Claude, OpenAI built one for GPT, Google built one for Gemini. Within a family (Claude Opus, Sonnet, Haiku), the vocabulary is usually the same. Different families assign different token IDs to the same word.

The vocabulary covers all languages, programming languages, math notation, and emojis. English typically gets 40–60% of the token slots. Lower-resource languages fragment into more tokens because they earned fewer slots.

### Tokens to vectors (embeddings)

Each token ID maps to a **starting vector** — a list of numbers representing what that token "means" to the model. For a frontier model, each vector has ~12,000 numbers (the **embedding dimension**).

**Why so many numbers?** Each number is one axis of meaning. With only 3 numbers, words with multiple similarities (`kitten` needs to be near both `cat` and `baby`) would collide. With 12,000, there's room for thousands of independent similarity relationships without collision.

Nobody designed what each number means. They were shaped by training. At the start they were random; after trillions of nudges they settled into useful patterns. Meaning emerged from the math, not from human labeling.

### The three levels

Example: `"The cat sat on the unbelievable mat."`

| Level | What it looks like | Count |
|---|---|---|
| Words | The, cat, sat, on, the, unbelievable, mat, . | 7 words |
| Tokens | `[The][ cat][ sat][ on][ the][ un][believ][able][ mat][.]` | 10 tokens |
| Vectors | 10 lists of 12,000 numbers each | 120,000 numbers |

---

## Part 2: Layers — how meaning gets shaped

### What layers do

Each token's starting vector is generic — the same regardless of context. `bank` starts with the same vector whether the sentence is about finance or rivers. Layers resolve this ambiguity.

A frontier model has ~96 layers. Each layer takes all the token vectors, lets every token look at every other token (**attention**), and outputs slightly refined vectors. After 96 rounds, each token's vector is fully shaped by its context.

### What each layer level handles

| Layers | What they handle | Example |
|---|---|---|
| 1–4 (early) | Grammar, spelling, word order | Detecting parts of speech |
| 5–15 (middle) | Relationships between words, facts | `bank` near `river` = geography |
| 16–96 (late) | Abstract meaning, tone, reasoning | Sarcasm, implication, intent |

### Key properties

- **Residual connections:** each layer adds a small adjustment to the previous vector rather than replacing it. Information accumulates.
- **Parallel:** at every layer, every token updates simultaneously, each absorbing signal from all the others.
- **Same start, different end:** `bank` in "I fished from the bank" ends up in the geography region; `bank` in "I deposited money at the bank" ends up in the finance region. Same starting vector, different journey, different endpoint.

### Dimensions vs. layers — the two knobs

| Configuration | Analogy | Result |
|---|---|---|
| Big dimensions + few layers | Huge pantry, unskilled chef | Fast but crude, misses subtlety |
| Small dimensions + many layers | Tiny pantry, skilled chef | Starved of material |
| Big dimensions + many layers | Huge pantry, skilled chef | Frontier model — expensive but capable |
| Both huge | Massive everything | Diminishing returns, costs explode |

Dimensions determine what the model *can* represent. Layers determine how well it *processes* what it has. Neither alone is enough.

---

## Part 3: Parameters and activations

### Parameters

**A parameter is one single number** — a float like `0.03412`, sitting in memory. "500 billion parameters" means 500 billion individual numbers, each shaped by training. Frozen after training — same for every user, every prompt.

### Activations

**Activations are temporary numbers** that appear while the model processes a specific prompt. The transformed vector for `cat` at layer 47 in your sentence is an activation — computed fresh each time, discarded when the response ends.

Parameters are the trained knowledge. Activations are the momentary thinking. The parameters didn't change when the model answered your question — the activations that flowed through those unchanged parameters did.

### Where all the parameters live — the three kinds of grids

Everything in the model is one of two things: a **grid of fixed numbers** (parameters), or a **list of numbers flowing through those grids** (the vector). Every parameter is one cell in one of three kinds of grids. A grid is just a matrix — rows and columns. Each cell is one parameter.

**1. The embedding table (start)**

Size: 200,000 tokens (rows) × 12,000 dimensions (columns) = **2.4 billion parameters**. Each token is a *row* of 12,000 numbers. Look up a token, grab its row — that's its starting vector.

**2. The layer grids (middle — the bulk)**

96 layers, each containing 6 grids:

```
Attention (4 grids):
  W_Q (Query):     12,000 x 12,000 = 144 million
  W_K (Key):       12,000 x 12,000 = 144 million
  W_V (Value):     12,000 x 12,000 = 144 million
  W_O (Output):    12,000 x 12,000 = 144 million

Feedforward (2 grids):
  Expand:          12,000 x 48,000 = 576 million
  Compress:        48,000 x 12,000 = 576 million

One layer total: ~1.7 billion parameters
96 layers total: ~163 billion parameters
```

Attention (the 4 W grids) lets each token look at every other token and gather relevant information. Feedforward expands the vector to a bigger workspace (48,000), transforms it, then compresses back to 12,000. What matters: these are grids the vector passes through, and they keep the vector at 12,000 numbers.

**3. The output matrix (end)**

Size: 12,000 dimensions (rows) × 200,000 tokens (columns) = **2.4 billion parameters**. This is the embedding table transposed — tokens are *columns* here instead of rows. The final vector gets dot-producted against each column to produce that token's logit.

**The total**

```
Embedding table:    2.4 billion   (1 grid)
96 layers:        163   billion   (6 grids each)
Output matrix:      2.4 billion   (1 grid)
                  -----------------
Total:            ~168 billion parameters
```

You **add** the cells of every grid. For a frontier model (wider grids, more layers), the same addition reaches ~500 billion. The layers dominate; the two end tables are small by comparison.

### The vector's journey through the grids

The grids are **frozen** (fixed after training). The vector **flows** through them, reshaped at every step. This is the single rule that ties the whole model together: **grids stay still, the list flows, and multiplying a list by a grid gives a new list.**

```
"the" (input token)
   |
[EMBEDDING TABLE - frozen]  grab "the"'s row -> starting vector [12,000]
   |
[LAYER 1 - frozen]   reshape -> [12,000]
[LAYER 2 - frozen]   reshape -> [12,000]
   ... (vector stays 12,000 numbers, values change each layer)
[LAYER 96 - frozen]  reshape -> final vector [12,000]
   |
[OUTPUT MATRIX - frozen]  final vector . each token's column
   |
logits [200,000]  ->  softmax  ->  probabilities
```

**How a layer reshapes the vector:** the layer's grid has 12,000 columns. The incoming vector is dot-producted against each column, producing 12,000 new numbers = the new vector. Same operation as the output matrix, but the layer's grid has 12,000 columns (keeps the vector at 12,000) while the output matrix has 200,000 columns (produces 200,000 logits).

The layers don't aim at any specific token. They refine the vector toward a rich, context-aware understanding of what should come next. Only at the output matrix does the final vector get compared against specific tokens to pick a winner.

---

## Part 4: Training — the complete picture

### The starting state

Before training, every parameter is a random number. The model predicts nonsense. Training turns random numbers into numbers that predict language well.

### Training data

Stored on ordinary hard drives in the lab's data center. Trillions of tokens scraped from the internet, books, code, Wikipedia. Just files on disk.

The text checks itself — no human labeling needed. Given `"The cat sat on the [?]"`, the correct answer `mat` is simply the next token in the file.

After training ends, the text pile is disconnected. The finished model has no access to it. Everything the model "knows" is whatever got pressed into the parameters during training, like footprints in clay. *(This is exactly why RAG exists — see Part 6.)*

### One training step — the six stages

**Stage 1: Grab the text (~1 ms).** The program grabs 128 chunks of continuous text, each ~8,000 tokens. Copied onto the GPU together. *Math: none, just moving data.*

**Stage 2: Forward pass (~100 ms).** Each chunk flows through all layers. At the top of layer 96, the model outputs a probability distribution over all 200,000 possible next tokens. The GPU also saves intermediate vectors for the backward pass. *Math: multiplication and addition at scale, plus softmax.*

**Stage 3: Measure the wrongness (~1 ms).** Compare predicted probabilities against the actual next token. Compute `L = -log(probability of correct token)`. Average across the batch. Result: one number, L. *Math: the -log formula.*

**Stage 4: Backpropagation (~200 ms).** Starting from L, walk backward through layer 96 → 95 → ... → 1. At each layer, compute the derivative for every parameter — the single number telling it "nudge this direction, this strongly." By the end: all parameters have a derivative. *Math: the chain rule.*

**Stage 5: Gradient descent (~50 ms).** Update all parameters at once: `new = old − learning_rate × derivative`. Learning rate ~0.0001. *Math: subtraction (plus smoothing via AdamW).*

**Stage 6: Repeat (~350 ms per step).** Grab new text. Repeat. A million steps total. L drops from ~12 (random) to ~2 (useful).

### What exists when — the lifecycle of information

| Information | Before step | During step | After step |
|---|---|---|---|
| Parameters | Exist (random or nudged) | Used in forward pass | Persist (slightly nudged) |
| L (one number) | Does not exist | Computed in forward pass | Gone — recomputed next step |
| Derivatives | Do not exist | Computed in backward pass | Gone — recomputed next step |
| Logits | Do not exist | Computed at layer 96 | Gone — recomputed next step |
| Probabilities | Do not exist | Computed via softmax | Gone — recomputed next step |
| Activations | Do not exist | Computed at every layer | Gone — recomputed next step |

**Only the parameters survive between steps.** Everything else is temporary. "Gone" does not mean "progress lost" — the improvement is preserved inside the nudged parameters. When step 2 computes fresh values from scratch, they come out slightly better because the parameters underneath improved.

### The loss function: why −log

`L = -log(probability of correct token)`. The log punishes bad guesses disproportionately hard:

| Correct token probability | L = −log(p) | Quality |
|---|---|---|
| 0.00001 (catastrophic) | 11.5 | Random garbage |
| 0.001 (terrible) | 6.9 | Basic patterns emerging |
| 0.05 (bad) | 3.0 | Grammatical but rambling |
| 0.85 (good) | 0.16 | Coherent, sensible |
| 1.0 (perfect, never happens) | 0.0 | Theoretical minimum |

### The four real formulas (standard ML terminology)

**Logits vs. probabilities — two different stages.** Not interchangeable:

```
Layer 96 outputs  -->  LOGITS (raw scores, can be any number)
                        | softmax
                      PROBABILITIES (between 0 and 1, sum to 100%)
```

Logits are what the model produces. Probabilities are what softmax converts them into. The loss is calculated from probabilities. The nudge is applied (indirectly) to logits via the parameters. When talking about what the model predicted → use "probability." When talking about the raw output → use "logit."

**Formula 1: Softmax** — converts logits to probabilities.

```
p_i = exp(z_i) / sum_j exp(z_j)
```

**Formula 2: Cross-entropy loss** — measures wrongness.

```
L = -log(p_correct)
```

**Formula 3: Gradient** — the derivative of L with respect to each logit. Computed by backpropagation.

```
dL/dz_i = p_i - y_i        (y_i = 1 for correct token, 0 for wrong)
```

```
mat (correct):    0.334 - 1 = -0.666  (negative -> logit should go UP)
banana (wrong):   0.331 - 0 = +0.331  (positive -> logit should go DOWN)
```

After a million steps, when well-trained:

```
mat (correct):    0.99 - 1 = -0.01       (almost no nudge needed)
banana (wrong):   0.00001 - 0 = +0.00001 (practically eliminated)
```

The whole training process narrows this gap — pushing the correct token's probability toward 1 and everything else toward 0.

**Formula 4: Gradient descent** — the actual nudge.

```
z_new = z_old - learning_rate x derivative
```

The learning rate (~0.0001) keeps each nudge tiny for stability. The minus sign means you always move opposite the derivative — always downhill on the L landscape.

### The complete chain

```
FORWARD PASS:
  Logits (z)          raw scores from layer 96, one per token
         | Formula 1: softmax
  Probabilities (p)   between 0 and 1, sum to 100%
         | Formula 2: cross-entropy
  Loss (L)            one number: -log(p_correct)

BACKWARD PASS:
  Derivatives (dL/dz) Formula 3 (backpropagation): p - y, one per logit

NUDGE:
  Updated params      Formula 4 (gradient descent): old - learning_rate x derivative
```

### The chicken-and-egg, resolved

To get a logit you need grids. To train the grids you need logits. Which comes first? Neither — it's a loop that spirals upward:

```
Random grids -> bad logits -> measure wrongness (L) -> nudge grids -> less-bad grids
     ^                                                                      |
     +----------------------------------------------------------------------+
                         repeat a million times
```

Logits are computed the same way at every stage — random, half-trained, or finished. The forward pass never changes; only the quality of the numbers inside the grids does. The logit is both the *output* of the current grids and the *fuel* used to improve them.

### The starting point

1. Fill every grid with random numbers.
2. Show the model its first sentence with the last token hidden.
3. Let it guess (badly).
4. Measure the wrongness (L is huge).
5. Nudge every parameter a tiny bit.
6. Grab a *different* sentence. Repeat a million times.

Random numbers in. A million corrections. Trained model out.

---

## Part 5: The three key concepts, summarized

- **Gradient descent** (the strategy): for each parameter, figure out which direction reduces L, move it a tiny bit that way. `new = old − learning_rate × derivative`.
- **Backpropagation** (the efficient technique): computes all derivatives at once by walking backward through the layers via the chain rule. Analogy: tracing a paper trail backward — by the time you reach the beginning, everyone's share is calculated.
- **The relationship:** Forward pass creates the hill (computes L). Backpropagation measures the slope (computes derivatives). Gradient descent moves each parameter downhill (the nudge). Three actors, three jobs, in that order, every step.

---

## Part 6: RAG — Retrieval Augmented Generation

### Why RAG exists

After training, the model has no access to the training data. It cannot look anything up. If you want it to answer from your private documents, you must hand it the relevant text in the prompt at query time. RAG is the system that finds and delivers that text.

### Embedding models

An embedding model is architecturally the same species as a chat model — a Transformer — but smaller (~1,500 dimensions, ~24 layers, ~700M parameters) and trained for a different job.

| | Chat LLM | Embedding model |
|---|---|---|
| Job | Predict the next token | Produce one vector per input text |
| Output | Text (words) | A vector (list of numbers) |
| Size | ~500 billion parameters | ~700 million parameters |
| Trained to | Predict text well | Put similar meanings near each other in vector space |

### Pooling — how many vectors become one

Inside the embedding model, a 500-word chunk becomes ~650 tokens, each with its own vector. After the layers process them, those 650 vectors are combined into one. This is **pooling** — the simplest method (mean pooling) averages all vectors position-by-position. Result: one vector representing the whole chunk.

### Cosine similarity — comparing vectors

Two vectors are compared by measuring the angle between them, ignoring length.

| Cosine similarity | Meaning |
|---|---|
| +1.0 | Identical meaning |
| +0.7 to +0.9 | Strongly related |
| +0.3 to +0.7 | Loosely related |
| 0.0 | Unrelated (perpendicular) |
| Negative | Actively opposite |

`pgvector`'s `<=>` operator computes cosine *distance* (1 − similarity). Lower = more similar.

### The two phases

**Phase 1: Ingestion (once, ahead of time)**

```
Document -> chunks (~500 words) -> embedding model (tokenize, layers, pool)
         -> one vector per chunk -> store [chunk_text, vector, source_metadata]
```

Batch job. Users never trigger it.

**Phase 2: RAG query (per user question)**

- **[R] Retrieval:** question -> same embedding model -> query vector -> cosine similarity search -> top matching chunks.
- **[A] Augmentation:** assemble a prompt combining retrieved chunks + question. Just string concatenation. No AI in this step.
- **[G] Generation:** send the augmented prompt to the chat model -> it generates the answer -> display to user.

### Key principles

- The **same** embedding model must be used at ingestion and query time. Different models = incompatible vector spaces.
- The chat model **never sees vectors**. Vectors do the retrieval; text does the generation. The model only receives the assembled text prompt.
- The query vector is just "your question, embedded the same way every chunk was embedded, so the two can be compared in the same space."

### Where embedding models come from

- **API from a provider** (OpenAI, Cohere, Voyage): send text, get a vector. Easiest.
- **Open-source download** (Hugging Face): run a pre-trained model locally. More control, no per-query cost.
- **Train from scratch:** costs millions, requires a research team. Not a realistic option.

---

## Part 7: What this means for building systems

Frontier labs grow brains. Most engineering work is building organisms *around* rented brains — and the competitive edge is how well the organism uses the brain it rents.

### For critical systems (finance, compliance)

A language model can never guarantee 100% correctness — it's a probability machine. For exact answers, use deterministic systems:

| Need | Solution | Correctness |
|---|---|---|
| Exact numbers | SQL query against a database | 100% correct |
| Meaning-based search | RAG with embeddings | Approximate but useful |
| Human-readable answer | LLM generates text from retrieved data | Good but not guaranteed |

No responsible system trusts an LLM alone for exact figures. The LLM is the presentation layer. The database is the source of truth.

---

*Written as a learning exercise. The core algorithm behind these models is public, simple, and fits in a document like this one — the moat was never the math. It's the data, the compute, and the accumulated engineering judgment.*
