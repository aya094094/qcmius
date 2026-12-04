"""Point d'entrée WSGI (PythonAnywhere, gunicorn…).

Les secrets GEMINI_API_KEY et APP_PASSWORD sont lus dans le fichier .env
placé à côté de ce fichier (jamais envoyé sur GitHub).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.app import create_app  # noqa: E402

application = create_app(ROOT)
