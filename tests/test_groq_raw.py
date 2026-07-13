import os
import requests
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

print(f"Key length: {len(api_key) if api_key else 'NOT FOUND'}")
print(f"Key repr (shows hidden characters): {repr(api_key)}")

url = "https://api.groq.com/openai/v1/chat/completions"
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}
payload = {
    "model": "llama-3.3-70b-versatile",
    "messages": [{"role": "user", "content": "Say hello in one short sentence."}]
}

response = requests.post(url, headers=headers, json=payload)
print(f"Status code: {response.status_code}")
print(f"Response: {response.text}")