"""Script de lancement `start.ps1`, vérifié par la lecture de son texte.

Le script n'est pas exécuté : il demande PowerShell, Ollama et Docker. Son
exécution est vérifiée à la main sur un clone neuf.
"""

import re
from pathlib import Path
from urllib.parse import urlsplit

from rag_provence.config import load_settings

SCRIPT = Path(__file__).resolve().parents[1] / "start.ps1"


def script_text() -> str:
    return SCRIPT.read_text(encoding="utf-8-sig")


def test_l_aide_et_les_messages_citent_le_nom_du_script() -> None:
    cited = set(re.findall(r"\.\\([\w-]+\.ps1)", script_text()))

    assert cited == {"start.ps1"}


def test_les_adresses_des_services_ne_sont_pas_ecrites_dans_le_script() -> None:
    # Elles viennent des réglages, variables RAG_ comprises : une copie dans le
    # script s'en écarterait (« localhost » y a coûté environ 2 s par connexion).
    settings = load_settings({})
    text = script_text()
    ports = [urlsplit(url).port for url in (settings.ollama_url, settings.qdrant_url)]

    assert "localhost" not in text
    assert [port for port in ports if str(port) in text] == []
