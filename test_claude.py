from anthropic import Anthropic

client = Anthropic()

def test_claude():
    print("Starting...")
    try:
        message = client.messages.create(
            model="claude-opus-4-1-20250805",
            max_tokens=1024,
            messages=[
                {"role": "user", "content": "Analyze this query: 'how to fix npm install errors'. What intent does it have and why might it fail in search?"}
            ]
        )
        print("Got response!")
        print(message.content[0].text)
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_claude()