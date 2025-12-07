#!/bin/bash
# 快速下载命令 - 复制这些命令到 macOS 终端运行

# ==========================================
# 在 macOS 终端运行以下命令
# ==========================================

# 1. 创建目录
mkdir -p ${PROJECT_ROOT}/data
cd ${PROJECT_ROOT}

# 2. 下载脚本文件
scp hpc-user@your-server:${PROJECT_ROOT}/step1_lda.py .
scp hpc-user@your-server:${PROJECT_ROOT}/step2_llm_sentiment.py .
scp hpc-user@your-server:${PROJECT_ROOT}/test_openai_api.py .

# 3. 下载配置文件
scp hpc-user@your-server:${PROJECT_ROOT}/requirements.txt .
scp hpc-user@your-server:${PROJECT_ROOT}/requirements_macos.txt .
scp hpc-user@your-server:${PROJECT_ROOT}/README.md .
scp hpc-user@your-server:${PROJECT_ROOT}/MACOS_SETUP.md .

# 4. 下载数据文件
scp hpc-user@your-server:${PROJECT_ROOT}/data/Combined_News_DJIA.csv ./data/
scp hpc-user@your-server:${PROJECT_ROOT}/data/processed_with_topics.csv ./data/

# 5. 设置权限
chmod +x step*.py test_openai_api.py

echo "下载完成！"
echo "下一步：查看 MACOS_SETUP.md"

