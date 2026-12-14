# Khmer Text-to-Speech Assignment

## Project Overview

Fine-tuning Spark-TTS 0.5B to generate understandable Khmer speech.

## Training Configuration

- Dataset: djsamseng/openslr-khmer-tts-asr
- Total samples: 2,906
- Training samples: 2,615
- Validation samples: 291
- Method: LoRA + full embedding adaptation
- Training steps: 600
- Learning rate: 1e-4
- GPU: NVIDIA RTX 4060 Laptop (8 GB)
- Training duration: 25 minutes 48 seconds

## Results

- Final training loss: 5.2246
- Final validation loss: 5.3371
- Generated understandable Khmer speech using transliteration.

## Features

- Native Khmer text input
- Automatic Khmer-to-Latin romanization using khnlp
- Khmer speech generation
- Audio playback and WAV download
- Docker-based web gateway

## How to Run

1. Clone this repository with Git LFS.
2. Open Spark_TTS_Khmer_Local.ipynb in Jupyter or VS Code.
3. Prepare the required Python and CUDA environment.
4. Download the original Spark-TTS pretrained model or run the notebook setup.
5. Run the notebook or restore the saved fine-tuned adapters.
6. Start the demo server using:

```python
exec(open("khmer_tts_demo/start_demo.py", encoding="utf-8").read())
```

7. Open a terminal inside khmer_tts_demo and run:

```bash
docker compose up -d
```

8. Access http://localhost:7860.

## Deployment

The web gateway runs inside Docker, while model inference runs locally on the NVIDIA GPU. The notebook model and inference functions must be initialized before starting the demo.

## Dataset

https://huggingface.co/datasets/djsamseng/openslr-khmer-tts-asr

## Base Model

https://huggingface.co/SparkAudio/Spark-TTS-0.5B

## Romanization Library

https://github.com/IDRI-LAB/Khmer-NLP-Tools