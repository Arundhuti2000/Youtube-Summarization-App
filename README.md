# YouTube Video Summarization App

A powerful YouTube video summarizer that uses local Llama models to generate comprehensive summaries from video transcripts.

## Features

- 🎥 Summarize any YouTube video with available captions
- 🤖 Uses local Llama models via llama-cpp-python (no API keys needed!)
- 📊 Handles long transcripts by chunking
- 💾 Download summaries as text files
- ⚙️ Customizable summarization parameters
- 🎨 Clean and intuitive Streamlit interface

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download a Llama Model

You need a GGUF format model. Popular options:

- **Llama 2 7B Chat** (Recommended for most users):
  ```bash
  wget https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF/resolve/main/llama-2-7b-chat.Q4_K_S.gguf
  ```

- **Llama 2 13B Chat** (Better quality, needs more RAM):
  ```bash
  wget https://huggingface.co/TheBloke/Llama-2-13B-chat-GGUF/resolve/main/llama-2-13b-chat.Q4_K_S.gguf
  ```

You can find more models at: https://huggingface.co/TheBloke

### 3. Run the App

```bash
streamlit run yt_summary.py
```

## Usage

1. **Start the app** using the command above
2. **Enter the model path** in the sidebar (or use the default)
3. **Paste a YouTube URL** in the input field
4. **Click "Summarize"** and wait for the magic to happen!
5. **View the summary** and optionally download it

## Configuration

### Model Settings (Sidebar)

- **Model Path**: Path to your GGUF model file
- **Max Summary Tokens**: Maximum length of the summary (100-2000)
- **Temperature**: Creativity of the output (0.0-1.0)
  - Lower values = more focused and deterministic
  - Higher values = more creative and varied
- **Top P**: Nucleus sampling parameter (0.0-1.0)

## How It Works

1. **Extract Video ID**: Parses the YouTube URL
2. **Fetch Transcript**: Uses YouTube Transcript API to get captions
3. **Chunk Processing**: Splits long transcripts into manageable chunks
4. **Summarization**: Uses Llama model to generate summaries
5. **Combination**: For long videos, combines chunk summaries into a final summary

## Project Structure

```
.
├── model_add.py        # Custom Llama CPP invocation layer for Haystack
├── yt_summary.py       # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Troubleshooting

### Model Loading Issues

- Ensure the model path is correct
- Check that you have enough RAM (4GB+ for 7B models, 8GB+ for 13B)
- Make sure the model is in GGUF format

### Transcript Issues

- Some videos don't have captions available
- Private videos can't be accessed
- Age-restricted videos may have limited access

### Performance

- First run might be slow as the model loads
- Longer videos take more time to process
- Consider using smaller models (7B vs 13B) for faster results

## System Requirements

- **RAM**: 8GB minimum (16GB recommended)
- **Storage**: ~5GB for model files
- **Python**: 3.8 or higher

## License

MIT License - Feel free to use and modify!

## Credits

- Built with [Streamlit](https://streamlit.io/)
- Uses [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- Powered by [Haystack](https://haystack.deepset.ai/)
- Transcript API: [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api)
