# Models

This project uses pretrained models served locally
through Ollama.

Language model: Qwen3.5 9B
Embedding model: nomic-embed-text

## Reproduce the model setup

ollama pull qwen3.5:9b
ollama pull nomic-embed-text

## Verify installation

ollama list

No additional model training or fine-tuning was
performed. The project evaluates retrieval and
tool-assisted inference using pretrained models.
