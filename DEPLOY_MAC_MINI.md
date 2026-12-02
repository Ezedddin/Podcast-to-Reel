# De webapp op de Mac mini zetten

De webapp draait dan altijd op de Mac mini. Je opent hem vanaf je laptop of telefoon in
hetzelfde wifi-netwerk via `http://<naam-van-je-mac-mini>.local:8000`, beveiligd met een wachtwoord.

Nodig: een Mac mini met Apple Silicon (M1 of nieuwer, 16 GB is genoeg), Homebrew
(https://brew.sh) en ~15 GB vrije ruimte (tijdelijk, tijdens het maken van het 4B-model).

## 1. Mac mini voorbereiden (eenmalig)
Op de Mac mini, in **System Settings**:
1. **General → Sharing → Remote Login**: aan. Dan kun je vanaf je laptop bestanden sturen.
   Onder het (i)-icoon zie je het adres, bijv. `ssh jouwnaam@Mac-mini.local`.
2. **Energy** (of **Battery/Energy Saver**): **Prevent automatic sleeping when the display is off**
   aan, en **Start up automatically after a power failure** aan.
3. **Users & Groups → Automatically log in as**: je account. De webapp start bij het inloggen,
   dus na een stroomstoring komt hij zo vanzelf terug.

## 2. Project ophalen van GitHub (op de Mac mini)
In Terminal op de Mac mini:
```bash
git clone https://github.com/Ezedddin/Podcast-to-Reel.git ~/pc_to_reel
```
De repo is privé: Git vraagt dan om je GitHub-gebruikersnaam en een **personal access token**
als wachtwoord (GitHub → **Settings → Developer settings → Personal access tokens**).
Of installeer GitHub Desktop of `gh` (`brew install gh`, dan `gh auth login`).

**Geheime bestanden staan niet op GitHub** (met opzet). Kopieer ze vanaf je laptop, uit de projectmap:
```bash
scp .env client_secret.json youtube_token.json jouwnaam@Mac-mini.local:~/pc_to_reel/
```
(Of zet ze via AirDrop in `~/pc_to_reel` op de Mac mini.)

Het 4B-model (2,2 GB) is te groot voor GitHub. Daarom staat alleen de adapter (85 MB) in de repo;
`setup_mac_mini.sh` maakt daar het model van. Daarvoor downloadt het eenmalig het basismodel
(~9 GB) en ruimt het daarna weer op.

Liever direct kopiëren zonder GitHub? Dat kan ook: `bash deploy/sync_to_mini.sh jouwnaam@Mac-mini.local`
vanaf je laptop (stuurt ook het kant-en-klare model en de geheime bestanden mee).

## 3. Wachtwoord instellen
Op de Mac mini, open `~/pc_to_reel/.env` en zet er een regel bij:
```
APP_PASSWORD=kies-een-lang-wachtwoord
```
Zonder wachtwoord weigert de webapp te starten op het netwerk: anders kan iedereen op je wifi
posten op je YouTube-kanaal.

## 4. Installeren en starten (op de Mac mini, in Terminal)
```bash
cd ~/pc_to_reel
bash deploy/setup_mac_mini.sh
bash deploy/install_service.sh
```
`setup_mac_mini.sh` installeert Python 3.14, ffmpeg en alle pakketten, downloadt Whisper en
MiniLM en maakt het 4B-model. Dat duurt eenmalig ~20-30 minuten. `install_service.sh` start de webapp op de achtergrond
en laat hem bij elke opstart vanzelf starten. Aan het eind staat het adres, bijv.
`http://Mac-mini.local:8000`.

Inloggen in de browser: de gebruikersnaam mag alles zijn, het wachtwoord is je `APP_PASSWORD`.

## Updates
Na een wijziging (op je laptop gepusht naar GitHub), op de Mac mini:
```bash
cd ~/pc_to_reel && git pull && bash deploy/install_service.sh
```
Is `requirements.txt` veranderd, draai dan eerst nog `bash deploy/setup_mac_mini.sh`.

## YouTube op de Mac mini
- `youtube_token.json` gaat mee met de kopie, dus je bent op de Mac mini al ingelogd.
- Staat je Google-app op **Testing**, dan verloopt dat token na 7 dagen. Het inlogvenster opent
  dan **op het scherm van de Mac mini**, niet op je laptop. Twee oplossingen:
  - log één keer per week in via het scherm van de Mac mini (of via Screen Sharing), of
  - zet in Google Cloud **Google Auth Platform → Audience → Publish app** (status
    **In production**). Je krijgt nog steeds de melding "Google hasn't verified this app", maar
    het token verloopt niet meer na 7 dagen. Voor alleen je eigen account is dat prima.
- Inplannen blijft werken als de Mac mini uit staat: YouTube publiceert zelf.

## Handig
- Stoppen: `bash deploy/install_service.sh stop`
- Logboek bekijken: `tail -f ~/pc_to_reel/logs/webapp.log`
- Alleen bereikbaar in je eigen netwerk. Wil je er ook buiten de deur bij, gebruik dan bijv.
  Tailscale (gratis), en zet de poort **niet** open in je router.
