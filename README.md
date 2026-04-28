# Cross-Domain Sentiment Classification using GNNs and AMR

A research project for CS 5134/6034: Natural Language Processing — predicting sentiment across product domains by combining Abstract Meaning Representations (AMR), Graph Neural Networks (GNN), and DistilBERT embeddings.

---

## Overview

Standard sentiment classifiers struggle when applied to domains they weren't trained on — a model trained on book reviews often performs poorly on electronics reviews. This project addresses that by encoding the **semantic structure** of text as a graph (via AMR) and processing it with a GNN, rather than relying solely on surface-level text features.

The model is trained on Amazon reviews from one product category (Books) and tested on another (Electronics) with no fine-tuning in between.

---

## Architecture

Text goes through two parallel pipelines whose outputs are fused before classification:

```
Input Text
    │
    ├──→ DistilBERT ──────────────────────────────────────────────┐
    │     (contextual text embeddings, dim=768)                   │
    │                                                             ▼
    └──→ AMR Parser (AMRLib BART-large)                   Cross-Attention Module
          ↓                                                       │
         AMR Graph (nodes = concepts, edges = relations)          ▼
          ↓                                               Sentiment Classifier
         BERT node embeddings                             (FC layers → 2 classes)
          ↓
         GCN (768 → 64 → 32)
         (graph embeddings, dim=32)
```

**Cross-Attention** projects both text and graph embeddings into a shared space (dim=256), computes attention weights, and produces a weighted combined representation for the classifier.

---

## Results

Trained on 2000 Books reviews, tested on 200 Electronics reviews (macro-averaged over 5 trials):

| Model | Accuracy | F1-Score |
|---|---|---|
| BERT only (no AMR) | 62% | — |
| AMR + DFS Linearization | 70% | 0.69 |
| **AMR + GNN (this project)** | **71%** | **0.73** |

The GNN approach preserves relational structure in AMR graphs that is lost when flattening them to sequences (linearization), leading to consistent improvement in F1-score.

**Text Clipping:** Truncating each review to its first 3 sentences reduced training time by up to 3× with only marginal accuracy loss — a practical trade-off given AMR parsing is the main performance bottleneck.

---

## Files

| File | Description |
|---|---|
| `nlp_project.py` | Full pipeline — data loading, AMR parsing, GCN, cross-attention, training and evaluation |
| `NLP_FinalReport.pdf` | Project report with methodology, results, and analysis |

---

## Dataset

**Multi-Domain Sentiment Dataset** — Amazon product reviews in XML format across 4 categories:

| Category | Used For |
|---|---|
| Books | Training (2000 samples) |
| Electronics | Testing (200 samples) |
| DVDs | Available |
| Kitchen | Available |

Each file is labeled positive or negative. The pipeline handles XML sanitization, binary sentiment labeling, and random sampling to manage memory.

---

## Key Components

**`GCN`** — Two-layer Graph Convolutional Network (`GCNConv` from PyTorch Geometric). Takes BERT-embedded AMR nodes as input and produces a graph-level embedding via mean pooling.

**`CrossAttentionModule`** — Projects text (768-dim) and graph (32-dim) embeddings into a shared 256-dim space, computes soft attention weights, and returns a weighted combination.

**`SentimentClassifier`** — Three-layer feedforward network (256 → 128 → 64 → 2) with ReLU activations for binary sentiment prediction.

---

## Requirements

```bash
pip install torch torch-geometric transformers sentence-transformers \
            amrlib penman pandas numpy scikit-learn
```

Download the AMR parsing model:
```
model_parse_xfm_bart_large-v0_1_0
```

Place the `Dataset/` folder in the project root with files named `positive_books.review`, `negative_electronics.review`, etc.

---

## Training

```bash
python nlp_project.py
```

Trains on Books, tests on Electronics by default. GPU is used automatically if available.

| Parameter | Value |
|---|---|
| Optimizer | Adam (lr=0.01) |
| Loss | Cross-Entropy |
| Epochs | 10 |
| GCN dims | 768 → 64 → 32 |
| Node embeddings | BERT (`bert-base-uncased`) |
| Text embeddings | DistilBERT (`distilbert-base-uncased`) |

---

## Reference

Li, S., Wang, Z., Jiang, X., & Zhou, G. — *Cross-Domain Sentiment Classification using Semantic Representation*
