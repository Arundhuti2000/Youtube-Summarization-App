import streamlit as st
from urllib.parse import urlparse, parse_qs
import os
import logging
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="YouTube Video Summarizer",
    page_icon="🎥",
    layout="wide"
)

def extract_video_id(url: str) -> Optional[str]:
    """Extract video ID from YouTube URL"""
    try:
        parsed_url = urlparse(url)
        
        if parsed_url.hostname in ['www.youtube.com', 'youtube.com']:
            if parsed_url.path == '/watch':
                return parse_qs(parsed_url.query)['v'][0]
            elif parsed_url.path.startswith('/embed/'):
                return parsed_url.path.split('/')[2]
            elif parsed_url.path.startswith('/v/'):
                return parsed_url.path.split('/')[2]
        elif parsed_url.hostname in ['youtu.be']:
            return parsed_url.path[1:]
        
        return None
    except Exception as e:
        logger.error(f"Error extracting video ID: {e}")
        return None

def get_transcript_simple(video_id: str) -> Optional[str]:
    """Get transcript - SIMPLIFIED VERSION"""
    try:
        # Import and try the simplest possible call
        from youtube_transcript_api._api import YouTubeTranscriptApi
        
        # This is the ONLY method that works in your version
        transcript_list = YouTubeTranscriptApi.get_transcripts([video_id])
        
        if video_id in transcript_list[0]:
            text = " ".join([entry['text'] for entry in transcript_list[0][video_id]])
            return text
        
        return None
        
    except Exception as e:
        logger.error(f"Transcript error: {e}")
        st.error(f"Transcript API Error: {str(e)}")
        st.info("Try: pip uninstall youtube-transcript-api && pip install youtube-transcript-api==0.6.1")
        return None

def download_audio_simple(url: str, output_filename: str = "temp_audio") -> Optional[str]:
    """Download audio - SIMPLIFIED and DEBUGGED"""
    try:
        import yt_dlp
        
        # Use absolute path
        output_path = os.path.abspath(output_filename)
        
        st.info(f"📁 Output will be: {output_path}")
        
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': output_path + '.%(ext)s',
            'quiet': False,  # Show output for debugging
            'no_warnings': False,  # Show warnings
            'extract_audio': True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            
            # Get the actual filename
            if 'requested_downloads' in info and info['requested_downloads']:
                actual_file = info['requested_downloads'][0]['filepath']
                st.success(f"✅ Downloaded to: {actual_file}")
                return actual_file
            
            # Try to find the file
            for ext in ['.webm', '.m4a', '.mp3', '.opus', '.ogg']:
                possible_file = output_path + ext
                if os.path.exists(possible_file):
                    st.success(f"✅ Found file: {possible_file}")
                    return possible_file
            
            st.error(f"❌ Download completed but file not found at {output_path}")
            return None
            
    except Exception as e:
        logger.error(f"Download error: {e}", exc_info=True)
        st.error(f"Download failed: {str(e)}")
        return None

def transcribe_simple(audio_file: str) -> Optional[str]:
    """Transcribe - SIMPLIFIED"""
    try:
        import whisper
        
        st.info("🤖 Loading Whisper base model...")
        model = whisper.load_model("base")
        
        st.info(f"🎙️ Transcribing: {audio_file}")
        result = model.transcribe(audio_file)
        
        return result["text"]
        
    except Exception as e:
        logger.error(f"Transcription error: {e}", exc_info=True)
        st.error(f"Transcription failed: {str(e)}")
        return None

def summarize_simple(transcript: str, model_path: str) -> str:
    """Summarize - SIMPLIFIED"""
    try:
        from model_add import LlamaCPPInvocationLayer
        
        # Truncate if too long
        if len(transcript) > 12000:
            transcript = transcript[:12000] + "..."
            st.warning(f"⚠️ Transcript truncated to 12000 chars")
        
        invocation_layer = LlamaCPPInvocationLayer(
            model_name_or_path=model_path,
            max_length=512,
            max_context=32000,
            verbose=False
        )
        
        prompt = f"""[INST]
Summarize this video transcript in bullet points. Include main topics and key points.

Transcript:
{transcript}

Summary:
[/INST]"""
        
        result = invocation_layer.invoke(
            prompt=prompt,
            max_tokens=400,
            temperature=0.7
        )
        
        return result[0] if result else "Could not generate summary"
        
    except Exception as e:
        logger.error(f"Summarization error: {e}", exc_info=True)
        return f"Error: {str(e)}"

def main():
    st.title("🎥 YouTube Video Summarizer")
    st.markdown('<style>h1{color: orange; text-align: center;}</style>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        model_path = st.text_input(
            "Model Path",
            value="llama-2-7b-32k-instruct.Q4_K_S.gguf"
        )
        
        st.markdown("---")
        st.markdown("### 🔍 Debug Info")
        
        # Check dependencies
        try:
            import yt_dlp
            st.success("✅ yt-dlp installed")
        except:
            st.error("❌ yt-dlp not installed")
            
        try:
            import whisper
            st.success("✅ whisper installed")
        except:
            st.error("❌ whisper not installed")
            
        try:
            from youtube_transcript_api._api import YouTubeTranscriptApi
            st.success("✅ youtube-transcript-api installed")
        except:
            st.error("❌ youtube-transcript-api not installed")
        
        # Check FFmpeg
        import subprocess
        try:
            subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
            st.success("✅ FFmpeg installed")
        except:
            st.error("❌ FFmpeg not installed")
            st.markdown("[Download FFmpeg](https://www.gyan.dev/ffmpeg/builds/)")

    # Main interface
    youtube_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    
    col1, col2 = st.columns(2)
    # with col1:
    #     use_transcript = st.checkbox("Try Transcript API first", value=False)
    with col2:
        use_audio = st.checkbox("Use Audio Download", value=True)
    
    if st.button("🚀 Summarize", type="primary") and youtube_url:
        video_id = extract_video_id(youtube_url)
        
        if not video_id:
            st.error("❌ Invalid YouTube URL")
            return
        
        st.success(f"✅ Video ID: {video_id}")
        
        # Check model
        if not os.path.exists(model_path):
            st.error(f"❌ Model not found: {model_path}")
            return
        
        transcript = None
        
        # # Try transcript API if selected
        # if use_transcript:
        #     with st.spinner("📝 Fetching transcript..."):
        #         transcript = get_transcript_simple(video_id)
        
        # Try audio download if needed
        if not transcript and use_audio:
            st.warning("⚠️ Transcript API failed or not selected. Trying audio download...")
            
            with st.spinner("⬇️ Downloading audio (this may take 1-3 minutes)..."):
                audio_file = download_audio_simple(youtube_url, f"audio_{video_id}")
            
            if audio_file:
                st.success(f"✅ Downloaded: {audio_file}")
                
                with st.spinner("🎙️ Transcribing audio (this may take 2-5 minutes)..."):
                    transcript = transcribe_simple(audio_file)
                
                # Cleanup
                try:
                    os.remove(audio_file)
                    st.info("🗑️ Cleaned up temp file")
                except:
                    pass
        
        # Summarize
        if transcript:
            st.success(f"✅ Got transcript ({len(transcript)} chars)")
            
            with st.expander("📄 View Transcript"):
                st.text_area("Full Transcript", transcript, height=200, label_visibility="collapsed")
            
            with st.spinner("✨ Generating summary..."):
                summary = summarize_simple(transcript, model_path)
            
            st.markdown("### 📊 Summary")
            st.markdown(summary)
            
            st.download_button(
                "⬇️ Download Summary",
                summary,
                f"summary_{video_id}.txt"
            )
            
            st.video(youtube_url)
        else:
            st.error("❌ Could not get transcript")
            st.info("""
            **Troubleshooting:**
            1. Check if video has captions
            2. Make sure FFmpeg is installed
            3. Try: `pip install --upgrade youtube-transcript-api yt-dlp`
            4. Test with a different video
            """)

if __name__ == "__main__":
    main()