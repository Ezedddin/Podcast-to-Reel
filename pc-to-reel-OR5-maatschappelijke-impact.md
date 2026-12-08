# OR5: Maatschappelijke impact van Podcast to Reel

Project: Podcast to Reel (persoonlijk project), december 2026.
Wat de tool doet: hij kiest uit een lange podcast de beste momenten, knipt die tot verticale reels met ondertitels en een titel, en kan ze op YouTube zetten.

## 1. Waarom dit stuk

De tool werkt technisch. Maar hij knipt video's van andere mensen, en in die video's zit vaak muziek: een intro-jingle, achtergrondmuziek of een stukje van een nummer. Die muziek is van iemand anders. Daarom wil ik weten wie er last van heeft als mijn tool die muziek in een reel zet, wat ik ertegen gedaan heb en waar ik zelf de grens leg.

## 2. Wie merkt er iets van?

| Wie | Wat er kan gebeuren |
|---|---|
| **Muzikanten en rechthebbenden** | Hun muziek wordt zonder toestemming of vergoeding hergebruikt in een reel van iemand anders. |
| **De maker van de podcast** | Hij heeft vaak een licentie voor de muziek in zijn eigen aflevering. Die licentie geldt niet voor mijn reel. |
| **Ik als gebruiker** | YouTube herkent de muziek (Content ID). Dan gaan de inkomsten naar de rechthebbende, wordt de video geblokkeerd, of krijg ik een strike. Na meerdere strikes kan een kanaal verdwijnen. |
| **De kijker** | Merkt weinig, behalve dat een video ineens weg is of geen geluid meer heeft. |

Het grootste nadeel ligt dus bij de mensen die de muziek gemaakt hebben. Zij zijn niet betrokken bij mijn tool en verdienen er niets aan.

## 3. Wat ik gebouwd heb

Op 2 december heb ik een muziekfilter toegevoegd (`music_check.py`). Het werkt in twee lagen:

1. **Het transcript.** YouTube-ondertitels schrijven vaak `[Music]` of `♪` als er muziek klinkt. Staat zo'n markering in het moment, dan valt het af. Dit is gratis en meteen klaar.
2. **Luisteren naar het geluid.** Niet elke muziek staat in de ondertitels, zeker zachte achtergrondmuziek niet. Daarom luistert een audiomodel (CLAP) naar het moment, per stuk van 5 seconden. Het vergelijkt het geluid met omschrijvingen van muziek ("background music under people talking", "a musical jingle or intro") en van gewone spraak. Krijgen de muziekomschrijvingen samen meer dan 50%, dan telt dat stuk als muziek.

Momenten met muziek vallen af en de tool neemt reservemomenten in de plaats. In de app zie je hoeveel momenten zijn overgeslagen en waarom. Op 3 december heb ik er ook voor gezorgd dat de check nooit stil wordt overgeslagen: als het model niet laadt, krijg je een foutmelding in plaats van een reel waarvan je denkt dat hij gecontroleerd is.

Het audiomodel draait lokaal op mijn eigen computer. Alleen het geluid van het gekozen moment wordt gedownload, niet de hele aflevering.

## 4. Mijn afweging: standaard uit

Op 4 december heb ik het filter optioneel gemaakt. Het staat standaard uit en je zet het aan met het vinkje "Muziek vermijden". De reden: luisteren kost 1 à 2 minuten per aflevering, en tijdens het testen en kiezen van momenten wil ik snel kunnen werken.

Ik heb erover nagedacht om het standaard aan te zetten. Dat is veiliger voor de rechthebbenden. Toch laat ik het uit, omdat niet elke reel online gaat. Veel reels maak ik om de tool te testen of om momenten te vergelijken. Daar is het wachten zonde.

Mijn regel is daarom: **voordat een reel openbaar gaat, zet ik het filter aan.** Het risico zit niet in het knippen, maar in het posten. Daar moet de controle dus gebeuren.

Eerlijk is wel: bij de twee reels die ik op 5 december openbaar heb gezet, heb ik niet vastgelegd of het filter aan stond. De app slaat dat nu nog niet op bij de reel.

## 5. Grenzen van het filter

- **Niet gemeten.** De grens van 50% heb ik gekozen, niet getest. Ik weet dus niet hoe vaak het filter muziek mist of gewone spraak voor muziek aanziet.
- **Zachte muziek.** Heel zachte achtergrondmuziek onder een gesprek kan erdoorheen glippen, en Content ID kan die wel herkennen.
- **Geen muziek is nog geen toestemming.** Ook zonder muziek blijft de video zelf van de podcastmaker. Het filter lost het muziekprobleem op, niet het auteursrecht op de podcast.

## 6. Andere dingen die ik zag

**Een AI-titel over zelfmoord die niet klopt.** Bij één openbare reel schreef het lokale taalmodel de titel *"Why Smart People Kill Themselves More Often"*. Het fragment gaat daar niet over: de sprekers maken grappen over iemand die "dom" is. De titel maakt er een feitelijke bewering over zelfmoord van. Dat is misleidend, en over een gevoelig onderwerp.

**Geen vermelding van de maker.** De YouTube-beschrijving noemt de stock-video's (Coverr), omdat Coverr dat vraagt, maar niet de podcast waar de clip uit komt.

**Polariserende data.** Van de 100 afleveringen in mijn dataset komen er 11 van Jubilee-debatten en 7 zijn interviews met Piers Morgan. Mijn ranker leert van wat veel views kreeg. Daardoor kan hij een voorkeur krijgen voor boze of schokkende momenten. Dit heb ik niet apart gemeten.

## 7. Wat ik ervan leer

Een model kan goed scoren en toch schade doen bij mensen die niet in beeld zijn, zoals de muzikant van de jingle. Mijn evaluatie (AA4) mat alleen of de tool dezelfde momenten vindt als clipkanalen. Muziek, eerlijke titels en bronvermelding zaten niet in die meting. Bij elk onderdeel kijk ik nu niet alleen naar "werkt het?", maar ook naar "wie wordt hier beter of slechter van?".

Een veilige optie hoeft niet altijd standaard aan te staan. Wel moet de controle op het juiste moment gebeuren: vlak voordat iets online gaat.

Volgende stappen:

- vastleggen bij elke reel of het muziekfilter aan stond;
- het filter testen op een paar momenten waarvan ik zeker weet of er muziek in zit;
- de podcastmaker automatisch noemen in de beschrijving;
- de reel met de misleidende titel offline halen of de titel aanpassen.
