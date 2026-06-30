import requests
import subprocess

url = "http://10.10.100.37:4123/v1/audio/speech"

payload = {
    "input": "Salam, necəsən. Mənim adım Nərgizdir. Bu streamingdir.",
    "voice": "Qiz2",
    "stream_format": "audio",
    "temperature": 0.3
}

# Start ffplay process (audio player)
player = subprocess.Popen(
    ["ffplay", "-autoexit", "-nodisp", "-loglevel", "quiet", "-"],
    stdin=subprocess.PIPE
)

# Stream HTTP response directly into ffplay
with requests.post(url, json=payload, stream=True) as response:
    response.raise_for_status()

    for chunk in response.iter_content(chunk_size=4096):
        if chunk:
            player.stdin.write(chunk)

player.stdin.close()
player.wait()