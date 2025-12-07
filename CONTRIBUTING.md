# Contributing to Data Mining Final Project Project

Thank you for your interest in contributing to this project!

## Development Setup

1. **Fork the repository**
2. **Clone your fork**:
   ```bash
   git clone https://github.com/your-username/data-mining-final-project-Project.git
   cd data-mining-final-project-Project
   ```

3. **Set up environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. **Configure API keys**:
   ```bash
   cp .env.example .env
   # Edit .env and add your OpenAI API key
   ```

## Code Style

- Follow PEP 8 style guide
- Use meaningful variable names
- Add docstrings to functions and classes
- Comment complex logic

## Pull Request Process

1. Create a feature branch: `git checkout -b feature/your-feature-name`
2. Make your changes
3. Test your changes
4. Commit with clear messages: `git commit -m "Add: description of changes"`
5. Push to your fork: `git push origin feature/your-feature-name`
6. Open a Pull Request

## Security

- **Never commit API keys or secrets**
- Use environment variables or `.env` file (which is gitignored)
- Check `.gitignore` before committing

## Questions?

Feel free to open an issue for questions or discussions.

