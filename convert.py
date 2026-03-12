from pydub import AudioSegment

def convert_mp3_to_wav(input_mp3_path, output_wav_path):
    """
    Converts an MP3 file to WAV format.

    Args:
        input_mp3_path (str): The path to the input MP3 file.
        output_wav_path (str): The path where the converted WAV file will be saved.
    """
    try:
        # Load the MP3 file
        sound = AudioSegment.from_mp3(input_mp3_path)

        # Export as WAV
        sound.export(output_wav_path, format="wav")
        print(f"Successfully converted '{input_mp3_path}' to '{output_wav_path}'")
    except Exception as e:
        print(f"Error converting file: {e}")

# Example usage:
input_file = "audios/1-W.mp3"  # Replace with your MP3 file path
output_file = "audios/1-W.wav" # Desired output WAV file path

convert_mp3_to_wav(input_file, output_file)