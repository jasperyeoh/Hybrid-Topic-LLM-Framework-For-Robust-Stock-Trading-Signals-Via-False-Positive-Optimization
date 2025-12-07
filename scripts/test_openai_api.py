#!/usr/bin/env python3
"""
Test script to verify OpenAI API key and connection.
"""

import os
import sys

def test_openai_api():
    """Test OpenAI API connection with the provided key."""
    
    # API key from environment variable (REQUIRED)
    # SECURITY: Never hardcode API keys in source code!
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("❌ ERROR: OPENAI_API_KEY environment variable not set!")
        print("\nPlease set your API key:")
        print("  export OPENAI_API_KEY='your-api-key-here'")
        print("\nOr create a .env file (see .env.example)")
        return False
    
    print("Using API key from environment variable")
    
    print(f"API Key prefix: {api_key[:15]}...")
    print("\nTesting OpenAI API connection...")
    
    try:
        import openai
        
        client = openai.OpenAI(api_key=api_key, timeout=30.0)
        
        print("Sending test request to gpt-3.5-turbo...")
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "user", "content": "Say 'API test successful' if you can read this."}
            ],
            max_tokens=10,
            timeout=30.0
        )
        
        result = response.choices[0].message.content.strip()
        print(f"\n✅ SUCCESS! API key is valid and working!")
        print(f"   Response: {result}")
        print(f"   Model: gpt-3.5-turbo")
        print(f"\n✅ You can now run step2_llm_sentiment.py")
        return True
        
    except openai.AuthenticationError as e:
        print(f"\n❌ Authentication failed: Invalid API key")
        print(f"   Error: {str(e)}")
        return False
        
    except openai.APIConnectionError as e:
        print(f"\n⚠️  Connection error: Cannot reach OpenAI API")
        print(f"   This is likely a network/firewall issue")
        print(f"   Error: {str(e)}")
        print(f"\nPossible solutions:")
        print(f"   1. Check if server has internet access")
        print(f"   2. Check firewall settings")
        print(f"   3. Try using a proxy (if available)")
        print(f"   4. Try from a different network location")
        return False
        
    except Exception as e:
        print(f"\n❌ Unexpected error: {type(e).__name__}")
        print(f"   Details: {str(e)}")
        return False

if __name__ == "__main__":
    success = test_openai_api()
    sys.exit(0 if success else 1)

