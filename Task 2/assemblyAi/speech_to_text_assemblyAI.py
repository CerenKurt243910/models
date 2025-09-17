# %%
# first, !pip install assemblyai pandas

import assemblyai as aai
import pandas as pd
import re
from pathlib import Path

# MY SETTINGS
aai.settings.api_key = "f9e95b8f910d48b29010c036952a61b6"   # my key
audio_file = r"C:\Users\cerre\Desktop\audio.mp3"  # mp3 path
output_tsv = r"C:\Users\cerre\Documents\github\fae2-nlpr-group-group-24\transcribed_data_assemblyAI.tsv"
lang = "en"

# file readable?
with open(audio_file, "rb") as f:
    f.read(1)

# transcription config
config = aai.TranscriptionConfig(
    speech_model=aai.SpeechModel.universal,
    language_code=lang
)

# transcribe
transcript = aai.Transcriber(config=config).transcribe(audio_file)

if transcript.status == "error":
    raise RuntimeError(f"Transcription failed: {transcript.error}")

text = transcript.text or ""
print("Transcribed characters:", len(text))

# ---- Split into sentences (simple rule) ----
sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
print("Sentence count:", len(sentences))

# ---- Save as TSV with single column 'Sentence' ----
Path(output_tsv).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"Sentence": sentences}).to_csv(output_tsv, sep="\t", index=False)
print(f"Saved to: {output_tsv}")



