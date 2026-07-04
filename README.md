---
title: CausalOps Platform V1
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
sdk_version: "5.0"
app_file: api.py
pinned: false
---

# CausalOps Platform V1

**Q-SBI V1 Patent | Zero-Net AIOps Engine | Enterprise Sovereign Intelligence**

## Overview

CausalOps Platform V1 is a production-grade, air-gapped AIOps inference engine deployed on Hugging Face Spaces. The platform delivers real-time causal inference, root-cause analysis, and financial impact monitoring with zero network egress during inference.

## Architecture

- **Backend**: FastAPI (Python 3.10) serving the CausalOps v5.0 Singularity Engine
- **Frontend**: React 18 with IBM Carbon-inspired dark design system
- **Models**: On-device inference using saved PyTorch models (zero cloud API calls)
- **Network**: ZERO bytes consumed during inference

## Model Inventory (`saved_models/`)

| Model | File | Size |
|-------|------|------|
| MultiTask | `multitask_model.pth` | 0.15 MB |
| GNN | `gnn_model.pth` | 0.05 MB |
| Neural ODE | `ode_model.pth` | 0.06 MB |
| Symbolic | `symbolic_reasoner.joblib` | 0.05 MB |
| PINN | `pinn_validator.pth` | 0.00 MB |
| MetaLearner | `meta_learner.joblib` | 0.00 MB |
| Knowledge Graph | `knowledge_graph.pkl` | 0.00 MB |
| Feature Engineering | `feature_engineering.pkl` | 0.02 MB |
| Metadata | `metadata.json` | 0.00 MB |
| Weights | `model_weights_only.pth` | 0.26 MB |
| Checkpoint | `full_checkpoint.pth` | 0.26 MB |

## Deployment

1. Upload all model files to `saved_models/`
2. Push to Hugging Face Space (Docker mode)
3. Access via Space URL

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | React Dashboard |
| GET | `/api/health` | System health |
| GET | `/api/models` | Loaded model inventory |
| POST | `/api/infer` | Single-tick inference |
| POST | `/api/batch` | Multi-tick batch |
| WS | `/ws` | Real-time streaming |

## License

Patent: Q-SBI V1 | Egyptian Patent Office (EGPO) | May 2026  
Author: Islam Ashraf_Salah