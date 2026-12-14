# Khmer Text-to-Speech Assignment

## Project Overview

Fine-tuning Spark-TTS 0.5B to generate understandable Khmer speech using Khmer transliteration as the model input.

## Training Configuration

- **Dataset:** djsamseng/openslr-khmer-tts-asr
- **Input column:** Transliteration
- **Total samples:** 2,906
- **Training samples:** 2,615
- **Validation samples:** 291
- **Method:** LoRA + full embedding adaptation
- **Training steps:** 600
- **Learning rate:** 1e-4
- **GPU:** NVIDIA RTX 4060 Laptop (8 GB)
- **Training duration:** 25 minutes 48 seconds

## Results

- Final training loss: 5.2246
- Final validation loss: 5.3371
- Generated understandable Khmer speech using transliteration.
- Transliteration produced better speech quality than direct Khmer script in our experiments.

## Khmer Text Preprocessing and Romanization

Since the fine-tuned model uses Khmer transliteration (Latin script) as its input, an additional preprocessing module is required to support native Khmer text.

The system uses Khmer character detection to identify the input format. If the input contains Khmer characters, it automatically converts the text into Latin script using the `khnlp` Romanizer. If the input is already in Latin script, it is passed directly to the fine-tuned model.

The romanization output is converted to lowercase to match the training dataset format.

**Example:**

- Khmer input: ស្ពាន កំពង់
- Transliteration: `span kampung`
- Output: Generated Khmer speech

**System workflow:**

Native Khmer Text → Khmer Character Detection → Romanization → Fine-tuned Spark-TTS → BiCodec Decoder → Khmer Speech

**Resources used:**

- Hugging Face dataset containing Khmer text and transliteration: https://huggingface.co/datasets/djsamseng/openslr-khmer-tts-asr
- Khmer Romanization library: https://github.com/IDRI-LAB/Khmer-NLP-Tools
- Pretrained Romanization model: https://github.com/IDRI-LAB/Khmer-NLP-Tools/blob/main/khnlp/inference/romanize/model.bin

## Features

- Native Khmer and Latin text input
- Automatic Khmer character detection
- Automatic Khmer-to-Latin romanization using `khnlp`
- Khmer speech generation
- Audio playback and WAV download
- Docker-based web gateway

## How to Run

1. Clone this repository with Git LFS.
2. Open `Spark_TTS_Khmer_Local.ipynb` in Jupyter or VS Code.
3. Prepare the required Python and CUDA environment.
4. Download the original Spark-TTS pretrained model or run the notebook setup.
5. Run the notebook or restore the saved fine-tuned adapters.
6. Install the Khmer romanization library and its required dependencies.
7. Start the demo server using:

```python
exec(open("khmer_tts_demo/start_demo.py", encoding="utf-8").read())
```

8. Open a terminal inside `khmer_tts_demo` and run:

```bash
docker compose up -d
```

9. Access http://localhost:7860.

## Deployment

The web gateway runs inside Docker, while model inference runs locally on the NVIDIA GPU. The notebook model and inference functions must be initialized before starting the demo.

## Limitations

- Khmer pronunciation may not be perfect for every sentence.
- Native Khmer input with spaces between words is recommended.
- Independent reloading of the saved fine-tuned model has not yet been verified.
- The application is deployed locally using a hybrid Docker architecture.

## Dataset

https://huggingface.co/datasets/djsamseng/openslr-khmer-tts-asr

## Base Model

https://huggingface.co/SparkAudio/Spark-TTS-0.5B

## Romanization Library

https://github.com/IDRI-LAB/Khmer-NLP-Tools
