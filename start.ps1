<#
.SYNOPSIS
    Lance la démo : Ollama, Qdrant (Docker), vérification, puis API et page web.

.DESCRIPTION
    Démarre ce qui ne tourne pas encore (Ollama, Docker Desktop, conteneur Qdrant),
    vérifie les dépendances, lance le serveur et ouvre la page dans le navigateur.
    Ctrl+C arrête le serveur. Ollama et Qdrant restent démarrés.

    Le téléchargement du Corpus et son indexation ne sont pas lancés par ce script :
    voir le README.

.PARAMETER Installer
    Télécharge d'abord les modèles Ollama et le reranker.

.PARAMETER Port
    Port du serveur web (8000 par défaut).

.PARAMETER SansNavigateur
    N'ouvre pas le navigateur.

.EXAMPLE
    .\start.ps1

.EXAMPLE
    .\start.ps1 -Installer -Port 8080
#>
[CmdletBinding()]
param(
    [switch]$Installer,
    [ValidateRange(1, 65535)]
    [int]$Port = 8000,
    [switch]$SansNavigateur
)

# Délais d'attente maximaux, en secondes.
$DelaiDocker = 180
$DelaiService = 60
$DelaiServeur = 300

$UrlPage = "http://127.0.0.1:$Port/"

function Write-Etape([string]$Message) {
    Write-Host ''
    Write-Host "== $Message" -ForegroundColor Cyan
}

function Stop-Lancement([string]$Message) {
    Write-Host ''
    Write-Host "Erreur : $Message" -ForegroundColor Red
    exit 1
}

# Interrompt le script si la dernière commande externe a échoué.
function Assert-Succes([string]$Commande) {
    if ($LASTEXITCODE -ne 0) {
        Stop-Lancement "la commande « $Commande » a échoué (code $LASTEXITCODE)."
    }
}

function Test-Url([string]$Url) {
    try {
        $null = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
        return $true
    } catch {
        return $false
    }
}

function Test-Docker {
    docker info *> $null
    return ($LASTEXITCODE -eq 0)
}

function Wait-Condition([scriptblock]$Condition, [int]$Secondes, [string]$Echec) {
    $limite = (Get-Date).AddSeconds($Secondes)
    while (-not (& $Condition)) {
        if ((Get-Date) -gt $limite) { Stop-Lancement $Echec }
        Start-Sleep -Seconds 2
    }
}

function Start-Demo {
    Write-Etape 'Prérequis'
    $liens = @{
        uv     = 'https://docs.astral.sh/uv/'
        ollama = 'https://ollama.com/'
        docker = 'https://www.docker.com/products/docker-desktop/'
    }
    foreach ($outil in 'uv', 'ollama', 'docker') {
        if (-not (Get-Command $outil -ErrorAction SilentlyContinue)) {
            Stop-Lancement "$outil est introuvable. Installation : $($liens[$outil])"
        }
    }
    Write-Host 'uv, ollama et docker sont disponibles.'

    # Une seconde instance échouerait sur le port : on rouvre simplement la page.
    try {
        $page = Invoke-WebRequest -Uri $UrlPage -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
    } catch {
        $page = $null
    }
    if ($page -and $page.Content -match 'Assistant RAG Provence') {
        Write-Host "La démo tourne déjà sur $UrlPage"
        if (-not $SansNavigateur) { Start-Process $UrlPage }
        return
    }
    $ecoute = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    if ($ecoute | Where-Object { $_.Port -eq $Port }) {
        Stop-Lancement "le port $Port est déjà utilisé. Essayez : .\start.ps1 -Port $($Port + 1)"
    }

    Write-Etape 'Environnement Python'
    uv sync
    Assert-Succes 'uv sync'

    # Adresses des services et noms des modèles : ceux des réglages du projet,
    # variables RAG_ comprises.
    $reglages = uv run python -c 'import dataclasses, json; from rag_provence.config import load_settings; print(json.dumps(dataclasses.asdict(load_settings())))' | ConvertFrom-Json
    Assert-Succes 'lecture des réglages'
    $UrlOllama = $reglages.ollama_url.TrimEnd('/') + '/api/tags'
    $UrlQdrant = $reglages.qdrant_url.TrimEnd('/') + '/collections'

    Write-Etape 'Ollama'
    if (-not (Test-Url $UrlOllama)) {
        Write-Host 'Démarrage d''Ollama...'
        Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden
        Wait-Condition { Test-Url $UrlOllama } $DelaiService 'Ollama ne répond pas.'
    }
    Write-Host 'Ollama répond.'

    Write-Etape 'Docker et Qdrant'
    if (-not (Test-Docker)) {
        $dockerDesktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
        if (-not (Test-Path $dockerDesktop)) {
            Stop-Lancement 'Docker ne répond pas : démarrez Docker puis relancez le script.'
        }
        Write-Host 'Démarrage de Docker Desktop (cela peut prendre une minute ou deux)...'
        Start-Process -FilePath $dockerDesktop
        Wait-Condition { Test-Docker } $DelaiDocker 'Docker Desktop ne répond pas.'
    }
    docker compose up -d
    Assert-Succes 'docker compose up -d'
    Wait-Condition { Test-Url $UrlQdrant } $DelaiService 'Qdrant ne répond pas.'
    Write-Host 'Qdrant répond.'

    if ($Installer) {
        Write-Etape 'Téléchargement des modèles'
        foreach ($modele in $reglages.llm_model, $reglages.embedding_model) {
            ollama pull $modele
            Assert-Succes "ollama pull $modele"
        }
        uv run hf download $reglages.reranker_model
        Assert-Succes "uv run hf download $($reglages.reranker_model)"
    }

    Write-Etape 'Vérification'
    uv run python -m rag_provence verifier
    if ($LASTEXITCODE -ne 0) {
        Write-Host ''
        Write-Host 'Modèle ou reranker manquant : .\start.ps1 -Installer'
        Write-Host 'Collection absente : téléchargez le Corpus puis indexez-le :'
        Write-Host '  $env:RAG_WIKIMEDIA_CONTACT = "votre-contact"'
        Write-Host '  uv run python -m rag_provence.corpus telecharger --manifeste corpus/manifeste.json'
        Write-Host '  uv run python -m rag_provence indexer --manifeste corpus/manifeste.json'
        Stop-Lancement 'des dépendances manquent (voir ci-dessus).'
    }

    Write-Etape "Serveur sur $UrlPage (Ctrl+C pour l'arrêter)"
    $ouverture = $null
    if (-not $SansNavigateur) {
        # Le serveur occupe la console : une tâche de fond attend qu'il réponde
        # pour ouvrir le navigateur.
        $ouverture = Start-Job -ArgumentList $UrlPage, $DelaiServeur -ScriptBlock {
            param($url, $secondes)
            $limite = (Get-Date).AddSeconds($secondes)
            while ((Get-Date) -lt $limite) {
                try {
                    $null = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
                    Start-Process $url
                    return
                } catch {
                    Start-Sleep -Seconds 1
                }
            }
        }
    }
    try {
        uv run python -m rag_provence servir --port $Port
        Assert-Succes 'servir'
    } finally {
        if ($ouverture) { Remove-Job -Job $ouverture -Force }
    }
}

# Les chemins du projet (data, eval, docker-compose.yml) sont relatifs à sa racine.
Push-Location -LiteralPath $PSScriptRoot
try {
    Start-Demo
} finally {
    Pop-Location
}
