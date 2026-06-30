import requests

url = "http://10.10.70.11:8888/v3/chat"

headers = {
    "Authorization": "Bearer pat_66aa45e53f4421970334146dc6e830845411d4a7ef7c5cfa495109b0ada4ce03",
    "Content-Type": "application/json"
}

payload = {
    "bot_id": "7621883627223121920",
    "user_id": "7621883462198231040",
    "stream": True,
    "additional_messages": [
        {
            "role": "user",
            "content": "Men ev tikmey istiyirem pulum yoxdu neceye bawa geler",
            "content_type": "text"
        }
    ]
}

try:
    with requests.post(
        url,
        headers=headers,
        json=payload,
        stream=True,
        timeout=(5, 300)
    ) as response:

        response.raise_for_status()

        for chunk in response.iter_lines(decode_unicode=True):
            if not chunk:
                continue

            # handle SSE
            if chunk.startswith("data:"):
                chunk = chunk[5:].strip()

            print(chunk)

except requests.exceptions.RequestException as e:
    print("Request failed:", e)