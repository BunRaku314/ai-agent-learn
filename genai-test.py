import os
from google import genai
from google.genai import types

# 从当前目录的 .env 读取环境变量，返回 dict，不更改 os.environ
def load_dotenv(dotenv_path=".env"):
    env_vars = {}
    if not os.path.exists(dotenv_path):
        return env_vars
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in env_vars:
                env_vars[key] = value
    return env_vars

env_vars = load_dotenv()

def generate():
    # Initialize the GenAI client，优先使用 .env 里读取的值，若不存在或空则从系统环境变量取
    api_key = env_vars.get("GENAI_API_KEY")
    if not api_key:
        api_key = os.getenv("GENAI_API_KEY")
    client = genai.Client(
        api_key=api_key
    )
    # Create a generation request
    model = "gemini-2.5-flash"
    content = [
        types.Content(
            role="User",
            parts=[types.Part(text="What is the capital of France?")],
        ),
    ]
    tools = [
        types.Tool(googleSearch=types.GoogleSearch()),
    ]

    generate_content_config = types.GenerateContentConfig(
        tools = tools,
    )

    for chunk in client.models.generate_content_stream(
        model = model,
        contents = content,
        config = generate_content_config,
    ):
        print(chunk.text, end="")

if __name__ == "__main__":
    api_key_to_print = env_vars.get("GENAI_API_KEY")
    if not api_key_to_print:
        api_key_to_print = os.getenv("GENAI_API_KEY")
    print(api_key_to_print)
    generate()