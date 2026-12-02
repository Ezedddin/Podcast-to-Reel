# YouTube koppelen (eenmalig, ±10 minuten)

De uploader gebruikt de officiële YouTube Data API v3. Daarvoor heb je een eigen
Google Cloud-project nodig. Dat is gratis, en jij logt zelf in met je Google-account.
De menunamen hieronder staan zoals Google ze in het Engels toont.

## 1. Project en API
1. Ga naar https://console.cloud.google.com/ en log in met het Google-account van je kanaal.
2. Linksboven: **Select a project → New project**, naam bijv. `pc-to-reel` → **Create**.
   Zorg daarna dat dit project linksboven geselecteerd is.
3. Menu (☰) **APIs & Services → Library** → zoek **YouTube Data API v3** → **Enable**.

## 2. Toestemmingsscherm
1. Menu **APIs & Services → OAuth consent screen**. In de nieuwe versie heet dit
   **Google Auth Platform**; klik daar op **Get started**.
2. **App information**: app name `pc-to-reel`, **User support email** = je eigen e-mail → **Next**.
3. **Audience**: kies **External** → **Next**.
4. **Contact information**: je eigen e-mail → **Next** → vink de voorwaarden aan → **Create**.
5. Ga naar **Audience** (of **Test users** in de oude versie) → onder **Test users**:
   **+ Add users** → je eigen Gmail-adres → **Save**.
   De app blijft in **Testing**; dat is prima voor jezelf.

## 3. Inloggegevens (credentials)
1. Menu **APIs & Services → Credentials → + Create credentials → OAuth client ID**.
   In de nieuwe versie: **Google Auth Platform → Clients → + Create client**.
2. **Application type**: **Desktop app**, name `pc-to-reel` → **Create**.
3. Klik op **Download JSON** en sla het bestand op als
   `client_secret.json` in de projectmap (naast `webapp.py`).

Maak **geen API key** aan: daarmee kun je alleen openbare gegevens lezen, niet uploaden.

## 4. Eerste keer inloggen
Klik in de webapp bij een reel op **Nu op YouTube zetten** (of plan er een in). Er opent
een browservenster: kies je kanaal-account. Je krijgt de melding
*"Google hasn't verified this app"*, dat klopt, want het is je eigen testapp. Klik op
**Continue** en sta **"Manage your YouTube videos" / upload videos** toe. Daarna wordt
`youtube_token.json` opgeslagen en hoef je niet opnieuw in te loggen.

Houd `client_secret.json` en `youtube_token.json` privé: deel ze niet en zet ze niet online.

## Goed om te weten
- **Inplannen**: de video wordt als *privé* geüpload met een publicatietijd. YouTube zet hem
  zelf op dat moment openbaar, dus je computer mag dan uit staan.
- **Limiet**: standaard ~6 uploads per dag (quotum 10.000 eenheden, een upload kost 1600).
  Je verbruik zie je onder **APIs & Services → Enabled APIs & services → YouTube Data API v3 → Quotas**.
- **Testing-modus**: het inlogtoken van een app in **Testing** verloopt na 7 dagen. Klik dan
  opnieuw op uploaden en log opnieuw in.
- **Nieuwe API-projecten**: YouTube kan video's van niet-geverifieerde API-projecten op
  privé houden tot het project een audit heeft doorlopen. Staat je eerste upload op
  "Private (locked)", vraag dan de audit aan via het formulier dat YouTube Studio laat zien
  (**YouTube API Services – Audit and Quota Extension Form**).
