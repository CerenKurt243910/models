import argparse
import whisper
import pandas as pd
import nltk

nltk.download("punkt", quiet=True)

def transcribe_audio(mp3_file: str, output_file: str, language: str = "en") -> None:
    """
    Transcribes an mp3 file using OpenAI Whisper and saves sentences to CSV.

    Parameters
    ----------
    mp3_file : str
        Path to the input mp3 file.
    output_file : str
        Path to the output CSV file.
    language : str, optional
        Language code for Whisper (default: "en").
    """

    print(f"Loading Whisper model on GPU...")
    model = whisper.load_model("large")

    print(f"Transcribing {mp3_file} ...")
    result = model.transcribe(mp3_file, language=language, fp16=True)

    full_text = result["text"].strip()

    sentences = nltk.sent_tokenize(full_text, language="english")

    df = pd.DataFrame(sentences, columns=["Sentence"])
    df.to_csv(output_file, index=False, encoding="utf-8")

    print(f"Transcription complete. Saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Whisper speech-to-text script")
    parser.add_argument("mp3_file", help="Path to input mp3 file")
    parser.add_argument(
        "--output", default="transcribed_data_whisper_large.csv",
        help="Path to output CSV file"
    )
    parser.add_argument(
        "--language", default="en", help="Language code (default: 'en')")
    args = parser.parse_args()

    transcribe_audio(args.mp3_file, args.output, args.language)

if __name__ == "__main__":
    main()
