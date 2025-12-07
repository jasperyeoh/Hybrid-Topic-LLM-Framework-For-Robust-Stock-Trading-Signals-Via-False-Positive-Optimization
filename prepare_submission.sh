#!/bin/bash
# 准备项目提交压缩包
# 排除不必要的文件，只包含核心代码、数据和文档

echo "============================================================"
echo "准备项目提交压缩包"
echo "============================================================"

# 项目名称
PROJECT_NAME="data-mining-final-project_Project"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ARCHIVE_NAME="${PROJECT_NAME}_${TIMESTAMP}.zip"

echo ""
echo "创建临时目录..."
TEMP_DIR=$(mktemp -d)
echo "临时目录: $TEMP_DIR"

echo ""
echo "复制核心文件..."

# 复制所有Python脚本
echo "  - Python脚本..."
cp step*.py "$TEMP_DIR/" 2>/dev/null
cp test_*.py "$TEMP_DIR/" 2>/dev/null

# 复制文档
echo "  - 文档文件..."
cp *.md "$TEMP_DIR/" 2>/dev/null
cp *.txt "$TEMP_DIR/" 2>/dev/null
cp *.sh "$TEMP_DIR/" 2>/dev/null

# 复制数据目录（排除大文件）
echo "  - 数据文件..."
mkdir -p "$TEMP_DIR/data"
cp data/*.csv "$TEMP_DIR/data/" 2>/dev/null
# 不复制大的JSON缓存文件
# cp data/*.json "$TEMP_DIR/data/" 2>/dev/null

# 复制分析结果
echo "  - 分析结果..."
if [ -d "analysis_results" ]; then
    cp -r analysis_results "$TEMP_DIR/"
fi

if [ -d "optimization_results" ]; then
    cp -r optimization_results "$TEMP_DIR/"
fi

# 创建.gitignore（如果不存在）
if [ ! -f "$TEMP_DIR/.gitignore" ]; then
    cat > "$TEMP_DIR/.gitignore" << EOF
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python

# Virtual Environment
venv/
env/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo

# Data (large files)
data/*.json
data/sentiment_cache*.json

# OS
.DS_Store
Thumbs.db
EOF
fi

# 创建提交说明
cat > "$TEMP_DIR/SUBMISSION_README.txt" << EOF
============================================================
Initial project import Submission
============================================================

项目名称: Quantifying Global Macro Narratives
提交日期: $(date +"%Y-%m-%d %H:%M:%S")

核心成果:
- 最佳AUC: 0.6082 (60.82%)
- 最佳准确率: 0.6021 (60.21%)
- 统计显著性: p=0.023 < 0.05
- 假阳性减少: 46.3%

项目结构:
- scripts/step1_lda.py: LDA主题建模
- scripts/step2_llm_sentiment_v2.py: LLM多维度情感分析
- scripts/step3_*.py: ML分类（4个版本）
- scripts/step4_comprehensive_analysis.py: 综合分析
- scripts/step5_optimize_false_positives.py: 假阳性优化

文档:
- README.md: 完整项目文档（1001行）
- THEORETICAL_DISCUSSION.md: 理论基础
- ANALYSIS_SUMMARY.md: 分析总结
- FALSE_POSITIVE_OPTIMIZATION.md: 假阳性优化报告
- FINAL_REPORT_GUIDE.md: Final Report写作指南

数据:
- data/processed_with_topics.csv: Step 1输出
- data/processed_with_sentiment_v2.csv: Step 2输出
- data/classification_results*.csv: Step 3结果
- analysis_results/: Step 4分析结果
- optimization_results/: Step 5优化结果

运行说明:
1. 安装依赖: pip install -r requirements.txt
2. 设置OpenAI API key: export OPENAI_API_KEY="your-key"
3. 按顺序运行: scripts/step1 → scripts/step2 → scripts/step3 → scripts/step4 → scripts/step5

注意:
- 本项目在macOS上开发和测试
- 需要OpenAI API key运行Step 2
- 所有路径使用相对路径，跨平台兼容

============================================================
EOF

echo ""
echo "创建压缩包..."
cd "$TEMP_DIR"
zip -r "$ARCHIVE_NAME" . -x "*.pyc" -x "__pycache__/*" > /dev/null 2>&1

# 移动压缩包到项目目录
mv "$ARCHIVE_NAME" "$OLDPWD/"

echo ""
echo "============================================================"
echo "✅ 提交压缩包已创建: $ARCHIVE_NAME"
echo "============================================================"
echo ""
echo "文件大小:"
ls -lh "$OLDPWD/$ARCHIVE_NAME" | awk '{print "  " $5}'
echo ""
echo "包含内容:"
unzip -l "$OLDPWD/$ARCHIVE_NAME" | tail -1
echo ""
echo "清理临时文件..."
rm -rf "$TEMP_DIR"
echo "✅ 完成！"
echo ""

