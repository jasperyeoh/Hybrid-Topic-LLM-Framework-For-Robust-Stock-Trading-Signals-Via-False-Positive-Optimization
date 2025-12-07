#!/bin/bash
# Setup script for configuring proxy to access OpenAI API
# This script helps configure proxy settings if your server cannot directly access OpenAI

echo "=========================================="
echo "OpenAI API Proxy Configuration Helper"
echo "=========================================="
echo ""

# Check current proxy settings
echo "Current proxy settings:"
echo "  HTTP_PROXY: ${HTTP_PROXY:-not set}"
echo "  HTTPS_PROXY: ${HTTPS_PROXY:-not set}"
echo ""

# Option 1: Set proxy environment variables
echo "Option 1: Set proxy via environment variables"
echo "  export HTTP_PROXY='http://your-proxy-server:port'"
echo "  export HTTPS_PROXY='http://your-proxy-server:port'"
echo ""

# Option 2: Use OpenAI proxy service
echo "Option 2: Use OpenAI-compatible proxy service"
echo "  Edit scripts/step2_llm_sentiment.py and set:"
echo "  OPENAI_BASE_URL = 'https://your-proxy-service.com/v1'"
echo ""

# Option 3: Test connection
echo "To test connection, run:"
echo "  python3 scripts/test_openai_api.py"
echo ""

# Check if we can reach OpenAI
echo "Testing connection to api.openai.com..."
if curl -I --connect-timeout 5 https://api.openai.com 2>&1 | grep -q "200\|301\|302"; then
    echo "  ✅ Direct connection to OpenAI API works!"
elif [ -n "$HTTP_PROXY" ] || [ -n "$HTTPS_PROXY" ]; then
    echo "  ⚠️  Direct connection failed, but proxy is configured"
    echo "  Try: curl -I --proxy \$HTTPS_PROXY https://api.openai.com"
else
    echo "  ❌ Cannot reach OpenAI API directly"
    echo "  You need to configure a proxy or use a proxy service"
fi

