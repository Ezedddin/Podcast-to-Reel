# Podcast to Reel – AA5 + PL4: Uitleg aan twee doelgroepen

**AA5** (communicatie afstemmen op doelgroepen met verschillende belangen) · **PL4** (initiatief, kennis delen, bijdragen aan de ontwikkeling van anderen)

> **Context.** Podcast to Reel is mijn persoonlijke project (15 november – 7 december 2026): een tool die uit een lange podcast de beste momenten kiest en er verticale reels van maakt. Ik onderzocht welk model dat het beste doet (eigen ranker, ChatGPT, fijn-afgestelde Qwen), adviseerde welke route de tool moet gebruiken, en keek wie er geraakt wordt als de tool clips online zet.
>
> Dit is deel 5 van 5. Samen laten de delen alle subgoals van Analysing & Advising en Personal Leadership zien. Stukken tussen [vierkante haken] vul ik zelf in.

Ik leg dezelfde app uit aan twee groepen. **Developers** (een medestudent en een docent) moeten de AI-kant begrijpen: wat gebeurt er als je ergens op klikt, en welk model doet wat? **Gebruikers zonder technische achtergrond** (twee vrienden) willen weten hoe ze er een reel mee maken en welke opties ze moeten kiezen.

| | **Developer** | **Gebruiker** |
|---|---|---|
| **Belang** | Hoe werkt het, welk model doet wat, waarom deze keuzes? | Hoe maak ik een reel, wat moet ik aanklikken? |
| **Vorm** | Per knop de stappen erachter, met modelnamen, bestanden en cijfers | Per knop één zin over wat je ziet en wanneer je hem gebruikt |
| **Taal** | Vaktermen: distillatie, ridge-regressie, embeddings, Whisper, CLAP | Gewone woorden: "de app luistert of er muziek in zit" |
| **Bewust weggelaten** | – | Modelnamen, scores, kosten in tokens |

### Versie voor developers: wat gebeurt er als je klikt?

| Knop / optie | Wat er gebeurt | Welke AI |
|---|---|---|
| **YouTube-link plakken + Kies momenten** | Transcript ophalen: eerst de ondertitels van YouTube; zijn die er niet, dan wordt de audio gedownload en lokaal uitgeschreven. Daarna de "Most replayed"-heatmap ophalen. Het transcript wordt in duizenden overlappende kandidaat-fragmenten geknipt; sponsorstukken worden eruit gefilterd. | Whisper (lokaal), alleen als er geen ondertitels zijn |
| **Eigen ranker (standaard aan)** | Elk fragment krijgt een MiniLM-embedding (hele fragment, eerste en laatste 15 woorden) plus woordtellingen. Twee ridge-regressies voorspellen "wat zou ChatGPT kiezen" en "wat kijken mensen terug". Eindscore = percentiel van ChatGPT-kop + percentiel van de echte heatmap (of van de voorspelde, als er geen heatmap is). De top N die niet overlappen, wordt getoond. ± 45 s voor 3 uur podcast. | Eigen model, getraind door distillatie van GPT-5.5 + heatmap (zie deel 1 (AA1 + PL3) en deel 2 (AA2 + PL1)) |
| **Titel en beschrijving per moment** | De ranker geeft alleen scores. Het lokale, fijn-afgestelde Qwen 4B-model leest het fragment en schrijft een hook-titel en waarom het moment werkt. | Qwen 3.5 4B (MLX, lokaal); 28% van deze titels is misleidend (deel 2, 2.2) |
| **ChatGPT** (optioneel) | Het hele transcript gaat in één keer naar GPT-5.5, dat 20 momenten met scores teruggeeft. Gratis als de aflevering al in de cache staat, anders ± $0,46. | GPT-5.5 (OpenAI API) |
| **Top** | Hoeveel momenten je wilt zien. | – |
| **Muziek vermijden** | Eerst zoeken naar `[Music]` of `♪` in het transcript. Daarna van elk moment alleen het stukje audio downloaden en per 5 seconden laten beoordelen: muziek of spraak? Momenten met muziek vallen af; er worden reservemomenten gekozen. 1–2 minuten extra. | CLAP (zero-shot audioclassificatie, lokaal) |
| **Maak reel** | Alleen dat stuk video in 1080p downloaden en exact knippen. Woord-timestamps met Whisper. Een virtuele camera volgt het gezicht van de spreker (9:16), wisselt tussen wijd en dichtbij op zinseinden en zoomt in op nadrukwoorden. B-roll zoeken bij Coverr (zoektermen van het lokale model). Hook-titel 5 seconden in beeld, karaoke-ondertitels, kleurcorrectie. | Whisper, Qwen 4B (titel, zoektermen), gezichtsdetectie |
| **Teksten opnieuw schrijven** | Het lokale model schrijft per platform een titel, beschrijving en hashtags op basis van wat er in de reel gezegd wordt. Je kunt ze daarna zelf aanpassen. | Qwen 4B (lokaal) |
| **Nu op YouTube zetten / Inplannen** | Upload via de officiële YouTube Data API. Bij inplannen gaat de video als privé omhoog met een publicatietijd; YouTube zet hem zelf openbaar. | – |
| **Exporteer voor TikTok en Reels** | TikTok en Instagram hebben geen open upload-API voor persoonlijke accounts, dus de app maakt een map met de video en een tekstbestand per platform. | – |

### Versie voor gebruikers: hoe maak je een reel?

1. **Plak een YouTube-link** van een podcast en klik op **Kies momenten**. De app leest wat er gezegd wordt en zoekt de stukken die het meest de moeite waard zijn. Dat gebeurt op je eigen computer en kost niks.
2. **Eigen ranker** staat al aan, laat die zo. **ChatGPT** hoef je niet aan te zetten; dat kost geld en is niet beter.
3. **Top** is hoeveel momenten je wilt zien. 10 is een goed begin.
4. Zet **Muziek vermijden** aan als je de reel gaat posten. Dan luistert de app of er muziek in een moment zit en slaat die over, zodat je geen copyright-claim krijgt. Het duurt wel 1–2 minuten langer.
5. Je ziet nu een lijst met momenten. Klik erop om ze te bekijken. Vind je er een goed, klik dan op **Maak reel**. De app maakt er een verticale video van met ondertitels en een titel.
6. **Lees de titel na.** Die is door de computer bedacht en klopt niet altijd met wat er gezegd wordt.
7. Bij **Posten** staan teksten voor YouTube, TikTok en Instagram. Pas ze aan als dat nodig is. Zet de naam van de podcast erbij.
8. Klik op **Nu op YouTube zetten**, of **Inplannen** voor later. Voor TikTok en Instagram klik je op **Exporteer**; dan krijg je de video en de tekst om zelf te posten.

### Wat ik bewust anders deed

- **Opbouw:** voor developers per knop *wat erachter gebeurt*; voor gebruikers per stap *wat je moet doen*, in de volgorde waarin je het tegenkomt.
- **Taal:** "MiniLM-embeddings en ridge-regressie" tegenover "de app zoekt de stukken die het meest de moeite waard zijn".
- **Waarschuwingen:** voor developers als meetresultaat (28% misleidende titels); voor gebruikers als handeling ("lees de titel na").
- **ChatGPT:** voor developers een vergelijking met kosten; voor gebruikers alleen "hoeft niet, kost geld en is niet beter".

### Feedback en wat ik veranderde

| Doelgroep | Wie | Reactie (samengevat) | Wat dit zegt over mijn uitleg | Wat ik aanpas |
|---|---|---|---|---|
| Developer | Jasper, medestudent | Maak er een explainer bij, dan is het voor docenten duidelijker wat er gebeurt. | Ook voor technische mensen is een tabel niet genoeg; ze willen het zien gebeuren | [ ] |
| Developer | David, docent | Hoe verwerk je de explainer in je project? Tijdens de demo moet je kunnen herleiden hoe het model werkt. | De uitleg moet in de app zelf zichtbaar zijn, niet alleen in een document | [bijv. per moment in de app laten zien waarom het gekozen is: score van de ranker en van de heatmap] |
| Gebruiker | [Vriend 1] | Mooi en handig, alle opties staan er duidelijk bij, maar de UI kan mooier. | De uitleg van de opties werkt; de vorm kan beter | [ ] |
| Gebruiker | [Vriend 2] | Mooi en handig, maar installeren vanaf GitHub is te moeilijk zonder technische ervaring. | Mijn uitleg begint pas als de app al draait; de stap ervoor mist | [ ] |

**Wat ik leer:** ik dacht dat developers genoeg hadden aan een technische beschrijving. Beide vroegen juist om een explainer: ook zij willen zien *hoe* het model een moment kiest, niet alleen lezen *dat* het werkt. Bij de gebruikers zat het probleem niet in de uitleg van de knoppen, maar in de drempel om te beginnen.

### Kennis gedeeld en effect (PL4)

- Ik heb de tool laten zien aan twee vrienden. Eén van hen gebruikt hem nu zelf om reels te maken. [Wat je hem leerde, wat hij nu zelf doet.]
- Vriend 2 wees me erop dat het zonde is om de tool voor mezelf te houden. [Wat je daarmee doet, bijv. een eenvoudige installatie.]
- Door de developer-uitleg kunnen Jasper en David zien hoe distillatie in de praktijk werkt: een groot model één keer als leraar, een klein model in het product. [Reactie of wat zij ermee deden, als dat er is.]

## Bijlagen

- `pc-to-reel-AA5-twee-doelgroepen.pdf` (eerste versie met twee doelgroepen)
