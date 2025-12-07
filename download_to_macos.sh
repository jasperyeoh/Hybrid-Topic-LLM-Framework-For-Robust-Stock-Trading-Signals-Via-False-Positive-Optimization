#!/bin/bash
# 自动下载脚本 - 从服务器下载文件到 macOS
# 使用方法: 在 macOS 上运行此脚本

# 配置
SERVER_USER="hpc-user"
SERVER_HOST="your-server-address"  # 请修改为实际服务器地址
SERVER_PATH="${PROJECT_ROOT}"
LOCAL_PATH="${PROJECT_ROOT}"

echo "=========================================="
echo "下载项目文件到 macOS"
echo "=========================================="
echo ""
echo "服务器: ${SERVER_USER}@${SERVER_HOST}"
echo "本地路径: ${LOCAL_PATH}"
echo ""

# 检查本地目录
if [ ! -d "$LOCAL_PATH" ]; then
    echo "创建本地目录..."
    mkdir -p "$LOCAL_PATH"
    mkdir -p "$LOCAL_PATH/data"
fi

cd "$LOCAL_PATH"

echo "开始下载文件..."
echo ""

# 下载脚本文件
echo "1. 下载脚本文件..."
scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/step1_lda.py .
scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/step2_llm_sentiment.py .
scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/test_openai_api.py .
echo "   ✓ 脚本文件下载完成"

# 下载配置文件
echo "2. 下载配置文件..."
scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/requirements.txt .
scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/requirements_macos.txt .
scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/README.md .
scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/MACOS_SETUP.md .
echo "   ✓ 配置文件下载完成"

# 下载数据文件
echo "3. 下载数据文件..."
scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/data/Combined_News_DJIA.csv ./data/
if scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/data/processed_with_topics.csv ./data/ 2>/dev/null; then
    echo "   ✓ processed_with_topics.csv 下载完成（如果已存在）"
else
    echo "   ℹ️  processed_with_topics.csv 不存在（需要运行 Step 1）"
fi
echo "   ✓ 数据文件下载完成"

# 下载运行脚本
echo "4. 下载运行脚本..."
if scp ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/run_macos.sh . 2>/dev/null; then
    chmod +x run_macos.sh
    echo "   ✓ run_macos.sh 下载完成"
fi

echo ""
echo "=========================================="
echo "下载完成！"
echo "=========================================="
echo ""
echo "文件位置: ${LOCAL_PATH}"
echo ""
echo "下一步："
echo "1. cd ${LOCAL_PATH}"
echo "2. 查看 MACOS_SETUP.md 了解设置步骤"
echo "3. python3 -m venv venv"
echo "4. source venv/bin/activate"
echo "5. pip install -r requirements_macos.txt"
echo "6. python3 step2_llm_sentiment.py"
echo ""

