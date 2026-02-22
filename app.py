import os
import tempfile
from io import BytesIO

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

st.set_page_config(page_title="AI Remix Studio", page_icon="audio", layout="wide")

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');
      :root {
        --bg-a: #fff8f1;
        --bg-b: #fef3c7;
        --card: #fffdf8;
        --text: #1f2937;
        --muted: #6b7280;
        --accent: #f97316;
        --accent-soft: #ffedd5;
        --line: #fed7aa;
      }
      .stApp {
        background:
          radial-gradient(1200px 500px at -10% -5%, #ffe4d6 0%, transparent 60%),
          radial-gradient(900px 500px at 110% 20%, #fde68a 0%, transparent 55%),
          linear-gradient(180deg, var(--bg-a), var(--bg-b));
        color: var(--text);
      }
      .block-container {
        max-width: 1100px;
        padding-top: 4.2rem;
        padding-bottom: 2.5rem;
      }
      .app-card {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 14px 40px rgba(180, 83, 9, 0.08);
        animation: rise 0.55s ease both;
      }
      .hero {
        background: linear-gradient(135deg, #fff7ed, #fffbeb);
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 1.1rem 1.2rem;
        margin-top: 0.35rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 12px 28px rgba(217, 119, 6, 0.08);
      }
      .hero-kicker {
        font-family: "Space Grotesk", sans-serif;
        font-size: 0.78rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #9a3412;
        margin-bottom: 0.2rem;
      }
      .hero-title {
        font-family: "Fraunces", serif;
        font-size: 2rem;
        line-height: 1.05;
        color: #7c2d12;
        margin: 0;
      }
      .hero-sub {
        font-family: "Space Grotesk", sans-serif;
        color: var(--muted);
        margin-top: 0.35rem;
      }
      .mini-card {
        background: #ffffffcc;
        border: 1px dashed var(--line);
        border-radius: 14px;
        padding: 0.75rem 0.85rem;
      }
      .mood-chip {
        display: inline-block;
        background: var(--accent-soft);
        border: 1px solid #fdba74;
        color: #9a3412;
        border-radius: 999px;
        padding: 0.25rem 0.65rem;
        font-size: 0.8rem;
        margin-bottom: 0.35rem;
        font-family: "Space Grotesk", sans-serif;
      }
      .stButton > button {
        border-radius: 12px !important;
        border: none !important;
        background: linear-gradient(90deg, #f97316, #fb923c) !important;
        color: #fff !important;
        font-family: "Space Grotesk", sans-serif !important;
        font-weight: 700 !important;
      }
      .stDownloadButton > button {
        border-radius: 12px !important;
        border: 1px solid #fdba74 !important;
      }
      [data-testid="stMetricValue"] {
        font-family: "Fraunces", serif;
        color: #7c2d12;
      }
      [data-testid="stSidebar"] * {
        font-family: "Space Grotesk", sans-serif;
      }
      @keyframes rise {
        from { transform: translateY(8px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
      }
      @media (max-width: 800px) {
        .hero-title { font-size: 1.55rem; }
        .block-container { padding-top: 3.4rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _audio_prompt_for_mood(mood: str) -> str:
    prompts = {
        "Energetic": "Create a short energetic instrumental vibe with bright rhythm.",
        "Calm": "Create a short calm ambient instrumental vibe with soft texture.",
        "Sad": "Create a short emotional low-tempo instrumental vibe.",
        "Happy": "Create a short upbeat cheerful instrumental vibe.",
    }
    return prompts.get(mood, "Create a short uplifting instrumental vibe.")


def _detect_mood(tempo: float, energy: float) -> tuple[str, str]:
    if tempo > 120 and energy > 0.1:
        return "Energetic", "Fast tempo and high energy detected."
    if tempo < 80:
        return "Calm", "Slow tempo indicates a relaxed style."
    if energy < 0.05:
        return "Sad", "Low energy indicates a softer emotional feel."
    return "Happy", "Balanced tempo and energy detected."


def analyze_audio(audio_path: str) -> dict:
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(tempo.item() if hasattr(tempo, "item") else tempo)
    energy = float(np.mean(librosa.feature.rms(y=y)))
    mood, explanation = _detect_mood(tempo=tempo, energy=energy)
    return {
        "y": y,
        "sr": sr,
        "tempo": tempo,
        "energy": energy,
        "mood": mood,
        "explanation": explanation,
    }


def _to_wav_bytes(y: np.ndarray, sr: int) -> bytes:
    buffer = BytesIO()
    sf.write(buffer, np.clip(y, -1.0, 1.0), sr, format="WAV")
    buffer.seek(0)
    return buffer.read()


def generate_local_remix(y: np.ndarray, sr: int, mood: str, strength: int) -> bytes:
    mood_profile = {
        "Energetic": (1.14, 2.0),
        "Calm": (0.92, -1.0),
        "Sad": (0.90, -2.0),
        "Happy": (1.06, 1.0),
    }
    base_rate, base_steps = mood_profile.get(mood, (1.04, 1.0))
    scale = max(0.0, min(1.0, strength / 100.0))
    rate = 1.0 + ((base_rate - 1.0) * scale)
    pitch_steps = base_steps * scale

    remixed = librosa.effects.time_stretch(y, rate=max(0.5, min(1.5, rate)))
    if abs(pitch_steps) > 0.01:
        remixed = librosa.effects.pitch_shift(remixed, sr=sr, n_steps=pitch_steps)

    # Mild harmonic saturation to make the remix feel more distinct.
    remixed = np.tanh(remixed * (1.0 + 0.85 * scale))
    peak = np.max(np.abs(remixed))
    if peak > 0:
        remixed = remixed / peak
    return _to_wav_bytes(remixed, sr)


def generate_cloud_audio(mood: str, token: str) -> bytes:
    prompt = _audio_prompt_for_mood(mood)
    client = InferenceClient(token=token, timeout=120)
    # Use a TTS-capable model to avoid task/model mismatch runtime errors.
    return client.text_to_speech(
        text=prompt,
        model="espnet/kan-bayashi_ljspeech_vits",
    )


def _format_cloud_error(err: Exception) -> str:
    base = str(err).strip() or repr(err)
    parts = [f"{type(err).__name__}: {base}"]
    response = getattr(err, "response", None)
    if response is not None:
        code = getattr(response, "status_code", None)
        body = getattr(response, "text", "")
        if code is not None:
            parts.append(f"HTTP {code}")
        if body:
            parts.append(body[:500])
    return " | ".join(parts)


if "remix_bytes" not in st.session_state:
    st.session_state.remix_bytes = None
if "remix_source" not in st.session_state:
    st.session_state.remix_source = None
if "cloud_error" not in st.session_state:
    st.session_state.cloud_error = None
if "remix_name" not in st.session_state:
    st.session_state.remix_name = "remix.wav"

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Creative Audio Lab</div>
      <h1 class="hero-title">AI Remix Studio</h1>
      <div class="hero-sub">Upload a track, detect mood, and export a polished remix in one flow.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    generation_mode = st.radio(
        "Generation mode",
        options=["Local Remix (Reliable)", "Cloud First + Local Fallback"],
        index=0,
    )
    remix_strength = st.slider("Remix strength", min_value=10, max_value=100, value=65, step=5)
    show_waveform = st.checkbox("Show waveform", value=True)
    show_cloud_error = st.checkbox("Show cloud error details", value=False)

uploaded_file = st.file_uploader("Upload audio file", type=["wav", "mp3"])

if uploaded_file is None:
    left, right = st.columns([2.2, 1.3])
    with left:
        st.markdown("<div class='app-card'>", unsafe_allow_html=True)
        st.info("Upload a WAV or MP3 file to start.")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='mini-card'>", unsafe_allow_html=True)
        st.markdown("**Best results**")
        st.write("- Use clips shorter than 60s\n- WAV gives cleaner output\n- Increase remix strength for stronger changes")
        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

file_bytes = uploaded_file.getvalue()
if not file_bytes:
    st.error("Uploaded file is empty.")
    st.stop()

suffix = os.path.splitext(uploaded_file.name)[1].lower() or ".wav"
mime = "audio/mpeg" if suffix == ".mp3" else "audio/wav"

with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
    tmp.write(file_bytes)
    tmp_path = tmp.name

try:
    analysis = analyze_audio(tmp_path)
except Exception as err:
    st.error(f"Audio analysis failed: {err}")
    st.stop()
finally:
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)

st.markdown("<div class='app-card'>", unsafe_allow_html=True)
st.subheader("Input Audio")
st.audio(file_bytes, format=mime)

col1, col2, col3 = st.columns(3)
col1.metric("Detected Mood", analysis["mood"])
col2.metric("Tempo (BPM)", f"{analysis['tempo']:.2f}")
col3.metric("Energy", f"{analysis['energy']:.4f}")
st.markdown(f"<span class='mood-chip'>Mood Profile: {analysis['mood']}</span>", unsafe_allow_html=True)
st.caption(analysis["explanation"])

if show_waveform:
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.plot(analysis["y"], color="#2563eb", linewidth=0.9)
    ax.set_title("Waveform")
    ax.set_xlabel("Samples")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)
st.markdown("</div>", unsafe_allow_html=True)

if st.button("Generate Remix", type="primary"):
    st.session_state.cloud_error = None
    with st.spinner("Generating remix..."):
        local_bytes = generate_local_remix(
            y=analysis["y"],
            sr=analysis["sr"],
            mood=analysis["mood"],
            strength=remix_strength,
        )
        st.session_state.remix_bytes = local_bytes
        st.session_state.remix_source = "Local DSP Remix"
        st.session_state.remix_name = f"local_remix_{analysis['mood'].lower()}.wav"

        if generation_mode == "Cloud First + Local Fallback":
            if HF_TOKEN:
                try:
                    cloud_audio = generate_cloud_audio(analysis["mood"], HF_TOKEN)
                    st.session_state.remix_bytes = cloud_audio
                    st.session_state.remix_source = "Cloud AI Audio"
                    st.session_state.remix_name = f"cloud_audio_{analysis['mood'].lower()}.wav"
                except Exception as err:
                    st.session_state.cloud_error = _format_cloud_error(err)
            else:
                st.session_state.cloud_error = "HF_TOKEN not set in .env. Using local remix."

if st.session_state.remix_bytes:
    st.markdown("<div class='app-card'>", unsafe_allow_html=True)
    st.subheader("Output")
    st.audio(st.session_state.remix_bytes, format="audio/wav")
    st.write(f"Source: **{st.session_state.remix_source}**")
    st.download_button(
        label="Download Remix",
        data=st.session_state.remix_bytes,
        file_name=st.session_state.remix_name,
        mime="audio/wav",
    )
    if st.session_state.cloud_error:
        st.warning("Cloud generation was not available. Local remix is provided.")
        if show_cloud_error:
            st.code(st.session_state.cloud_error, language="text")
    st.markdown("</div>", unsafe_allow_html=True)
