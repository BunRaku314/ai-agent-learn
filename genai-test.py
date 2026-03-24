import os
from google import genai
from google.genai import types

def generate():
    # Initialize the GenAI client
    client = genai.Client(
        api_key=os.getenv("GENAI_API_KEY")
    )
    # Create a generation request
    model = "models/gemini-2.5-flash"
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
    print(os.getenv("GENAI_API_KEY"))
    generate()