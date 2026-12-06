# Repo-root conftest, so it applies to both tests/ and the doctests under src/.
from pathlib import Path

from dotenv import load_dotenv

# Variables already set in the environment (e.g. by CI) take precedence.
load_dotenv(Path(__file__).parent / ".env")
