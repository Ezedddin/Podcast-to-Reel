# Mac mini: stap voor stap

Na deze stappen draait de webapp altijd op de Mac mini, ook na een herstart. Je opent hem
vanaf je laptop of telefoon (zelfde wifi) via `http://<naam-mac-mini>.local:8000`.

Doe alles in **Terminal op de Mac mini**, tenzij er "op je laptop" staat.

---

## Stap 1: Ga naar de projectmap
Heb je gecloned met `gh repo clone Ezedddin/Podcast-to-Reel`, dan heet de map `Podcast-to-Reel`:
```bash
cd ~/Podcast-to-Reel
```
Controle: `ls` laat o.a. `webapp.py` en de map `deploy` zien.

## Stap 2: Zet de geheime bestanden erin
Deze drie staan bewust niet op GitHub. Ze staan op je laptop, in de projectmap:
`.env`, `client_secret.json`, `youtube_token.json`.

**Op je laptop**, in Terminal (vervang `jouwnaam` en `Mac-mini` door de echte namen):
```bash
cd ~/Documents/oefen-projecten/pc_to_reel
scp .env client_secret.json youtube_token.json jouwnaam@Mac-mini.local:~/Podcast-to-Reel/
```
- De naam vind je op de Mac mini onder **System Settings → General → Sharing**: zet daar
  **Remote Login** aan; onder het (i)-icoon staat `ssh jouwnaam@Mac-mini.local`.
- Liever AirDrop? `.env` is verborgen in Finder: druk op **Cmd + Shift + .** om hem te zien.

Controle op de Mac mini: `ls -a` laat `.env`, `client_secret.json` en `youtube_token.json` zien.

## Stap 3: Kies een wachtwoord voor de webapp
```bash
echo "APP_PASSWORD=kies-hier-een-lang-wachtwoord" >> .env
```
Dit wachtwoord vraagt de browser straks. Zonder wachtwoord start de webapp niet op het netwerk.

## Stap 4: Installeren (eenmalig, ~20-30 minuten)
```bash
bash deploy/setup_mac_mini.sh
```
Dit installeert Python en ffmpeg (via Homebrew), de Python-pakketten, Whisper, en maakt het
4B-model uit de adapter (downloadt tijdelijk ~9 GB, ruimt het daarna op).
- Staat er "Homebrew ontbreekt"? Installeer het via https://brew.sh en doe stap 4 opnieuw.
- Aan het eind staat een controlelijst: alles moet `ok` zijn.

## Stap 5: Starten (en automatisch starten bij opstarten)
```bash
bash deploy/install_service.sh
```
Het adres staat onderaan, bijv. `http://Mac-mini.local:8000`. Open dat op je laptop of
telefoon. Gebruikersnaam: maakt niet uit. Wachtwoord: je `APP_PASSWORD`.

## Stap 6: Mac mini aan laten staan
In **System Settings** op de Mac mini:
- **Energy**: **Prevent automatic sleeping when the display is off** aan,
  **Start up automatically after a power failure** aan.
- **Users & Groups → Automatically log in as**: je account (de webapp start bij het inloggen).

---

## Later
| Wat | Commando (op de Mac mini, in de projectmap) |
|---|---|
| Update ophalen na een push | `git pull && bash deploy/install_service.sh` |
| Logboek bekijken | `tail -f logs/webapp.log` |
| Stoppen | `bash deploy/install_service.sh stop` |
| Weer starten | `bash deploy/install_service.sh` |

Is `requirements.txt` veranderd na een `git pull`, doe dan eerst `bash deploy/setup_mac_mini.sh`.

## YouTube
- Door `youtube_token.json` ben je op de Mac mini al ingelogd.
- Staat je Google-app op **Testing**, dan verloopt die login na 7 dagen en opent het
  inlogvenster op het scherm van de Mac mini. Voorkom dat via Google Cloud:
  **Google Auth Platform → Audience → Publish app** (status **In production**).
- Ingeplande video's gaan ook online als de Mac mini uit staat: YouTube publiceert zelf.

## Werkt iets niet?
- **Pagina laadt niet**: draait de service? `tail logs/webapp.log`. Zelfde wifi?
- **"Zet APP_PASSWORD in .env"**: stap 3 overgeslagen.
- **Geen b-roll**: `COVERR_API_KEY` staat niet in `.env` (stap 2).
- Plak de foutmelding in de chat, dan kijk ik mee.
