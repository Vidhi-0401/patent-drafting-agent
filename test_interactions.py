import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY")
if not api_key:
    raise SystemExit("No API key found. Put GEMINI_API_KEY=... in your .env file.")

model = os.getenv("GEMINI_MODEL") or os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite"

client = genai.Client(api_key=api_key)
interaction = client.interactions.create(
    model=model,
    input="Reply with one short sentence confirming the Gemini API is working.",
)

print(f"model: {model}")
print(interaction.output_text)
