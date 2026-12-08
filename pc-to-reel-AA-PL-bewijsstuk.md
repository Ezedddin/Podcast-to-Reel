# Podcast to Reel: welk model kiest het beste clipmoment, en wat leerde ik over mezelf?

Bewijsstuk voor **Analysing & Advising (AA1–AA5)** en **Personal Leadership (PL1–PL4)**, niveau 3.
Persoonlijk project, 15 november – 7 december 2026.

> **Leeswijzer.** Elk hoofdstuk noemt bovenaan welke subgoals het laat zien. De metingen in hoofdstuk 2 en 3 heb ik speciaal voor dit stuk opnieuw gedaan, zodat ik mijn eerdere conclusies kon controleren in plaats van herhalen. Stukken tussen [vierkante haken] vul ik zelf in na gesprekken.

---

## 0. Samenvatting

Podcast to Reel kiest uit een lange podcast de beste momenten en maakt er verticale reels van. Ik onderzocht welk model dat het beste doet, adviseerde welke route de tool moet gebruiken, en keek wie er geraakt wordt als de tool clips online zet.

- **Uitkomst:** mijn eigen ranker met de YouTube-heatmap is de beste keuze: hij is gratis, draait lokaal en scoort het hoogst (1,80 echte clips in de top 10).
- **Maar:** een nieuwe meting laat zien dat hij **niet aantoonbaar beter is dan ChatGPT**, wel aantoonbaar beter dan willekeurig kiezen en dan mijn fijn-afgestelde Qwen-modellen.
- **Kritisch op mezelf:** 15 van de 54 titels die mijn lokale taalmodel schreef, zijn misleidend. Eén ervan staat online. Mijn ranker kiest vaker polariserende momenten dan willekeurig kiezen.
- **Wat ik veranderde:** mijn advies en mijn manier van werken: eerst meten wat het kost en oplevert, dan pas groot bouwen. Voor het posten heb ik regels opgesteld, maar die volg ik nog niet allemaal (hoofdstuk 3).

---

## 1. Aanpak en keerpunten
**AA1** (aanpak kiezen en bijstellen) · **PL3** (zelf sturen, kritisch en verantwoord AI-gebruik)

Ik had geen vast plan. Ik koos steeds een volgende stap op basis van wat de vorige liet zien. Hieronder per stap: wat ik wilde weten, welke keuze ik maakte en **waarom**, welke alternatieven er waren, wat eruit kwam en wat ik daarna besloot. Alle cijfers komen uit mijn eigen scripts; de eerste experimenten heb ik voor dit stuk opnieuw gedraaid.

### Overzicht

| Stap | Datum | Vraag | Uitkomst | Besluit |
|---|---|---|---|---|
| 1 | 15–20 nov | Welke data laat zien wat een goed clipmoment is? | 365 echte clips uit 100 afleveringen | Alleen "pure" clips gebruiken |
| 2 | 19–20 nov | Kan een model aan beeld, geluid of tekst zien welk moment geclipt wordt? | Nauwelijks (AUC 0,52–0,65) | Andere aanpak nodig |
| 3 | 21 nov | Kan een groot taalmodel het wel? | Ja: duidelijk beter dan willekeurig | ChatGPT als leraar gebruiken |
| 4 | 23–26 nov | Kan een klein, gratis model ChatGPT nadoen? | Ja, even goed (met heatmap) | Wordt de standaard |
| 5 | 28 nov – 1 dec | Kan een klein taalmodel het, als het fijn-afgesteld wordt? | Nee: slechter dan de eigen ranker | Gestopt voor het kiezen |
| 6 | 2–5 dec | Hoe maak ik er een bruikbare tool van? | Webapp, reels, muziekfilter, posten | Zie hoofdstuk 2 en 3 |

---

### Stap 1: de data (15–20 november)

**Vraag:** waaraan kan ik zien wat een goed clipmoment is?

**Keuze: de Shorts die clipkanalen echt uit podcasts knipten.** Als een onafhankelijk kanaal een moment eruit knipt, vond iemand dat moment de moeite waard. Dat is een "label" dat ik gratis krijg.

| Alternatief | Waarom niet |
|---|---|
| Zelf momenten beoordelen | Kost veel tijd, en dan leert het model mijn smaak in plaats van wat kijkers willen |
| Alleen views gebruiken | Views zeggen meer over het kanaal en de gast dan over het moment (zie stap 2) |

**Keuzes binnen deze stap:**
- **Alleen "pure" clips** (de hele Short komt uit de bron, zonder voice-over of reactie). Een Short met commentaar of beelden van elders leert het model niets over het *moment* in de podcast. `verify_candidates.py` zoekt elke Short terug in de bron via de ondertitels: als er meer dan 10 seconden spraak niet in de bron staat, telt hij niet mee.
- **Ook momenten die níét geclipt zijn** (`sample_negatives.py`): een model moet ook voorbeelden zien van wat niet gekozen is. Die stukken hebben dezelfde lengtes als echte clips, zodat lengte alleen niets verraadt.
- **De "Most replayed"-heatmap van YouTube** als tweede signaal: die laat zien welke stukken kijkers terugspoelen, ook bij afleveringen zonder clips.
- **Whisper lokaal** als YouTube geen ondertitels geeft. YouTube blokkeert een IP-adres na ongeveer 10 ondertitelverzoeken; audio downloaden gaat via een andere, minder strenge route. Ik koos **mlx-whisper** omdat dat snel draait op de Apple-chip van mijn Mac.

**Uitkomst:** 365 pure clips uit 100 afleveringen, plus heatmaps en niet-geclipte stukken.

---

### Stap 2: kan een model het zien aan beeld, geluid of tekst? (19–20 november)

**Vraag:** kan een eenvoudig model aan de kenmerken van een moment zien of het geclipt wordt, of veel views krijgt?

**Keuze: eerst een simpele basislijn.** Per moment maakte ik drie soorten embeddings:

| Wat | Model | Waarom dit model |
|---|---|---|
| Beeld | CLIP (1 frame per seconde) | Bekend, klein, vangt gezichten, emotie en setting |
| Geluid | CLAP | Hetzelfde idee voor audio: toon, lachen, verheffen van stemmen |
| Tekst | MiniLM (all-MiniLM-L6-v2) | Klein en snel, draait lokaal |

Daarbovenop kenmerken over *hoe* iets gezegd wordt (`text_features.py`): de eerste en laatste woorden apart (de hook en de punchline), woordtellingen en zero-shot-scores.

Ik testte met **logistische regressie** en **kruisvalidatie per aflevering**: het model wordt altijd getest op afleveringen die het niet gezien heeft, net als bij een nieuwe podcast later. Een simpel model eerst, omdat ik wilde weten óf er signaal in zit voordat ik iets groots bouw.

**Uitkomst** (AUC: 0,5 = gokken, 1,0 = perfect):

| Vraag | Beste AUC |
|---|---|
| Geclipt of niet geclipt? | 0,59 (alle kenmerken samen); beeld, geluid en tekst los: 0,52–0,53 |
| Veel of weinig views? | 0,65 |

Daarna probeerde ik complexere modellen (`train_models.py`): SVM, een klein neuraal netwerk en boosting. Die scoorden 0,54–0,62 op nieuwe afleveringen, maar tot 1,00 op de trainingsdata: ze leerden uit het hoofd.

**Wat ik zag:** bijna geen signaal. Bovendien hangen views vooral af van de aflevering: een Trump-aflevering krijgt altijd meer views dan een niche-podcast.

**Bijsturing:** ik veranderde de vraag. Niet "welke clip gaat viraal", maar "welk moment is binnen *deze* aflevering het beste" (`train_ranking.py`, kenmerken gecentreerd per aflevering). Dat is ook de vraag die de tool later moet beantwoorden. Uitkomst: 0,60–0,69 (paarsgewijs). Beter, maar nog steeds zwak.

**Conclusie:** embeddings vangen vooral het *onderwerp*, niet of een moment een goed verhaal, een sterke hook of een duidelijk einde heeft. Daarvoor moet je de tekst begrijpen.

---

### Stap 3: een groot taalmodel als beoordelaar (21 november)

**Vraag:** kan een groot taalmodel, dat de hele aflevering leest, wel zien wat een goed moment is?

**Keuze: GPT-5.5 via de API, met het hele transcript in één keer.** Het model krijgt dezelfde criteria die een clip-editor gebruikt (emotie, verhaal, informatie, hook, los te begrijpen) en geeft 20 momenten met een score per criterium.
- *Hele transcript in één keer:* het model moet de context kennen om te zien of een moment los te begrijpen is.
- *Scores per criterium:* zo kan ik later zien *waarom* iets gekozen is, en kan een kleiner model die scores leren.
- *Waarom GPT-5.5:* [eigen reden: mijn code werkt ook met Claude Opus 5.5. Waarom koos je GPT-5.5? Bijv. tegoed dat je al had, of een eerste vergelijking.]

**Uitkomst:** op 5 testafleveringen (de eerste test) vond ChatGPT + heatmap 22 van de 50 echte clips, mijn embedding-model 16 en willekeurig 11. Op de latere testset van 20 afleveringen: ChatGPT 1,70 per top 10, willekeurig 1,02.

**Wat ik zag:** het werkt, maar:
- het kost ± $0,46 per aflevering (32.000 tokens in, 10.000 uit);
- het transcript gaat naar OpenAI;
- het is afhankelijk van een externe dienst.

**Bijsturing:** ChatGPT niet als product gebruiken, maar als **leraar**: het labelt één keer mijn dataset, en een klein model leert dat na.

---

### Stap 4: route A, een eigen klein model (23–26 november)

**Vraag:** kan een klein model dat lokaal en gratis draait, leren wat ChatGPT en de heatmap kiezen?

**Keuze: distillatie met ridge-regressie op tekst-embeddings** (`distill.py`).
- Elk kandidaat-fragment krijgt een MiniLM-embedding van het hele fragment, van de eerste 15 en de laatste 15 woorden, plus woordtellingen.
- Twee ridge-regressies: één voorspelt "hoe graag zou ChatGPT dit kiezen", de andere "hoe vaak kijken mensen dit terug".
- Eindscore: percentiel van de eerste + percentiel van de echte heatmap (of van de voorspelde, als er geen heatmap is).

**Waarom deze keuzes:**

| Keuze | Waarom | Alternatief |
|---|---|---|
| Distillatie | ChatGPT is nodig voor de labels, maar maar één keer; daarna gratis en privé | ChatGPT bij elke aflevering: ± $0,46 en het transcript gaat naar buiten |
| Ridge-regressie | Duizenden fragmenten per aflevering, maar weinig echte variatie; een lineair model met regularisatie overfit niet snel, traint in seconden en is uit te leggen | Een complexer model: in stap 2 hielpen SVM, een neuraal netwerk en boosting nauwelijks (beste 0,62 tegen 0,59), en ze leerden de trainingsdata uit het hoofd (train-AUC tot 1,00) |
| Eerste en laatste 15 woorden apart | De eerste seconden bepalen of iemand blijft kijken; het einde of er een punchline is | Alleen het hele fragment |
| Alleen tekst, geen beeld of geluid | In stap 2 voegden beeld en geluid bijna niets toe, en tekst is veel sneller | CLIP en CLAP erbij |
| Elk 3e fragment voor training | Naburige fragmenten overlappen bijna helemaal; zo is training sneller zonder informatie te verliezen | Alles gebruiken |
| MiniLM (384 getallen per tekst) | Ik heb het grotere bge-base getest (768 getallen). Over 51 afleveringen (5-voudige kruisvalidatie) scoorde MiniLM + heatmap **2,00** en bge + heatmap **1,75**. Groter was dus niet beter, en bge is trager en liep op mijn Mac met 16 GB geheugen vast bij grote batches. | bge-base-en-v1.5 |

**Uitkomst** (20 testafleveringen): eigen ranker 1,15, met heatmap **1,80**: even goed als ChatGPT (1,70), voor $0 en ± 45 seconden per aflevering van 3 uur.

**Besluit:** dit wordt de standaard in de app.

---

### Stap 5: route B, een eigen taalmodel fijn-afstellen (28 november – 1 december)

**Vraag:** route A geeft alleen scores, geen titel of uitleg. En misschien begrijpt een taalmodel dat de tekst echt leest, meer dan embeddings. Kan een klein taalmodel, fijn-afgesteld op de keuzes van ChatGPT, het net zo goed als ChatGPT?

**Keuzes:**

| Keuze | Waarom |
|---|---|
| **Qwen** als basismodel | Open model, goed in het volgen van instructies en JSON, in kleine maten beschikbaar |
| Eerst **Qwen 2.5 1.5B** | Past op de gratis T4-GPU van Colab |
| **QLoRA** (4-bit, LoRA r=16, 1 epoch, leersnelheid 2e-4) | Alleen kleine extra matrices trainen; past in weinig geheugen en duurt ± 1–2 uur |
| **Stukken van 15 minuten** (2,5 min overlap) | Een hele aflevering is gemiddeld ± 29.000 tokens, tot 96.000: te lang om op te trainen. Een stuk is ± 5.000 tokens. Door de overlap past elk moment altijd in één stuk. |
| Getest op **dezelfde 20 afleveringen** als route A | Eerlijke vergelijking; de testset gebruik ik één keer per versie |

**Uitkomst 1:** Qwen 2.5 1.5B scoorde **0,70**, slechter dan willekeurig (1,02).

**Bijsturing:** misschien is het model te klein of te oud. Ik probeerde **Qwen 3.5** (maart 2026, nieuwere architectuur) in **2B en 4B**, om te zien of grootte helpt. Vooraf legde ik een regel vast: *is 4B minder dan 0,3 beter dan 2B (de ruis bij 20 afleveringen), neem dan 2B, want die is twee keer zo snel en past op mijn Mac.*

**Uitkomst 2:** de eerste 4B-run was mislukt: **202 van de 204 antwoorden waren geen geldige JSON.** Het model ging eerst hardop "nadenken" ("The user wants me to select moments...") en kwam niet aan het antwoord toe. Ik heb de denkstap uitgezet (een leeg denkblok in de chat-template, bij trainen én genereren) en de run opnieuw gedaan.

**Uitkomst 3:** 2B **0,70**, 4B **1,10** (met heatmap 1,35). 4B is beter dan 2B, maar nog steeds onder de eigen ranker (1,80).

**Besluit:** gestopt met route B voor het kiezen van momenten. Het kost een GPU en uren training, en levert minder op dan een ridge-regressie die in seconden traint. Het 4B-model gebruik ik nog wel waar route A niets kan: **titels en beschrijvingen schrijven**. Daarvoor heb ik de adapter samengevoegd met het basismodel en naar 4-bit MLX omgezet (`prepare_local_llm.py`), zodat het lokaal op de Mac draait.

---

### Stap 6: een bruikbare tool (2–5 december)

| Keuze | Waarom | Alternatief |
|---|---|---|
| Webapp met alleen de standaardbibliotheek van Python | Geen extra framework nodig; één gebruiker tegelijk | Flask of FastAPI |
| Reels: virtuele camera die het gezicht volgt, ondertitels per woord (Whisper) | Een verticale video moet de spreker in beeld houden; de meeste mensen kijken zonder geluid | Vaste uitsnede in het midden |
| Titels door het lokale 4B-model | Gratis en lokaal; de ranker geeft zelf geen titels | ChatGPT: kost geld per titel |
| Muziekfilter met **CLAP** (zero-shot) + muziekmarkeringen in het transcript | CLAP kende ik al uit stap 2 en heeft geen gelabelde muziekdata nodig; de markeringen zijn gratis en direct | Een eigen classifier trainen: daar had ik geen data voor |
| YouTube via de officiële API, TikTok/Instagram als export | TikTok en Instagram hebben geen open upload-API voor persoonlijke accounts | – |

Na het posten van twee reels zag ik problemen met titels en bronvermelding. Dat staat in hoofdstuk 2 en 3.

---

### Hoe ik AI gebruikte (PL3)

Ik gebruikte AI bewust op drie verschillende manieren:
- **ChatGPT als leraar**, één keer per aflevering, niet in het eindproduct. Zo betaal ik niet per gebruiker en blijft het transcript lokaal.
- **Kleine lokale modellen in het product:** MiniLM (ranker), Qwen 4B (titels), CLAP (muziek), Whisper (transcript).
- **Een AI-assistent bij het programmeren.** De keuzes en het controleren deed ik zelf: elke route heb ik op dezelfde 20 apart gehouden afleveringen getest.

### Wat ik achteraf anders zou doen

- **Route B eerder klein testen.** Ik ben direct een volledige training gestart. Een proef met 3 afleveringen had laten zien dat het 1,5B-model het niet kon, en dat het 4B-model eerst ging "nadenken".
- **GPT-5.5 en Claude naast elkaar testen** voordat ik 98 afleveringen liet labelen. De leraar bepaalt wat alle kleinere modellen leren.
- Wél goed: de vaste testset van 20 afleveringen en de regel "kleiner dan 0,3 verschil is ruis". Daardoor kon ik de routes eerlijk vergelijken.

---

## 2. Kritisch op mijn eigen uitkomst
**AA2** (bronnen, AI-uitkomst, probleemstelling en eigen aannames bevragen) · **PL1** (patronen in mijn eigen handelen)

In mijn eerste advies schreef ik dat de eigen ranker "het hoogst scoort". Dat klopte, maar ik had niet gecheckt of het verschil echt was. Daarom heb ik drie aannames getest.

### 2.1 Aanname: "mijn ranker is de beste"

Test: dezelfde 20 afleveringen die geen model had gezien. Score = hoeveel van de top 10 momenten een echte clip raken. Met een **bootstrap** (10.000 keer opnieuw 20 afleveringen trekken) heb ik berekend hoe zeker die scores zijn.

| Methode | Score | 95%-interval |
|---|---|---|
| Willekeurig | 1,02 | 0,46 – 1,68 |
| ChatGPT | 1,70 | 0,95 – 2,50 |
| ChatGPT + heatmap | 1,65 | 0,95 – 2,45 |
| Eigen ranker | 1,15 | 0,45 – 2,00 |
| **Eigen ranker + heatmap** | **1,80** | **1,10 – 2,55** |
| Qwen 3.5 2B | 0,70 | 0,30 – 1,15 |
| Qwen 3.5 4B + heatmap | 1,35 | 0,75 – 2,05 |

| Vergelijking | Verschil | 95%-interval | Conclusie |
|---|---|---|---|
| Eigen + heatmap vs willekeurig | +0,78 | +0,32 – +1,25 | Echt beter |
| Eigen + heatmap vs eigen zonder heatmap | +0,65 | +0,25 – +1,10 | De heatmap helpt echt |
| Eigen + heatmap vs Qwen 4B + heatmap | +0,45 | −0,15 – +1,00 | Waarschijnlijk beter (93%), niet zeker |
| Eigen + heatmap vs ChatGPT | +0,10 | −0,55 – +0,70 | **Geen aantoonbaar verschil** |

**Wat dit verandert:** ik kan niet zeggen dat mijn ranker beter is dan ChatGPT. Ik kan wel zeggen dat hij **even goed** is, terwijl hij gratis en lokaal is. Dat is een eerlijker en nog steeds sterk argument. En zonder heatmap is hij zwak.

### 2.2 Aanname: "de titels van mijn lokale model kloppen"

De prompt zegt "true to what is said", maar niets controleert dat. Ik heb alle 54 titels die het 4B-model schreef naast het fragment gelegd (`titelcontrole.csv`).

| Oordeel | Aantal |
|---|---|
| Klopt | 29 (54%) |
| Overdreven of vaag, maar niet onwaar | 10 (19%) |
| **Misleidend:** zegt iets wat niet in het fragment staat | **15 (28%)** |

Voorbeelden van misleidend:
- *"Why he says smart people kill themselves more"*: het fragment is een grap over iemand die "dom" is. Een versie van deze titel staat online.
- *"The one reason he says Afghanistan invaded America"*: het is andersom.
- *"The one thing Ronaldo does first thing in the morning"*: het gaat over de geïnterviewde zelf, niet over Ronaldo.

Twee patronen die ik zonder deze controle niet had gezien:
- **Het model kopieert het voorbeeld uit de prompt.** "The *one* habit that made him rich" staat als stijlvoorbeeld in de prompt, met "do not copy". Het model gebruikte precies die titel 5 keer, en "*one*" in 18 van de 54 titels.
- **5 gekozen momenten zijn alleen muziek** (songteksten in één aflevering). De ranker herkent muziek niet; alleen het muziekfilter doet dat, en dat stond uit.

*Let op: de eerste beoordeling is gedaan met een AI-assistent. [Kijk de oordelen na in `titelcontrole.csv`, pas de aantallen aan als je het ergens niet mee eens bent, en schrijf dan: "daarna door mij nagekeken".]*

### 2.3 Aanname: "de ranker kiest gewoon goede momenten"

Mijn ranker leert van clipkanalen en van views. Ik vermoedde dat hij daardoor voorkeur krijgt voor boze of schokkende momenten. Om dat te meten liet ik een zero-shot-classificatiemodel (DeBERTa, lokaal) elk gekozen moment beoordelen op: ruzie of belediging, controversiële politieke of religieuze uitspraak, schokkende inhoud.

| Momenten | Aantal | Minstens één van de drie |
|---|---|---|
| Willekeurig gekozen | 200 | 38% |
| Eigen ranker + heatmap | 200 | 47% |
| ChatGPT + heatmap | 191 | 52% |
| Echte clips van clipkanalen | 133 | 60% |

**Wat dit zegt:** mijn ranker kiest vaker polariserende momenten dan toeval (+9 procentpunt), maar minder dan ChatGPT en minder dan echte clipkanalen. Hij neemt die voorkeur dus over van zijn leraren, in afgezwakte vorm.

**Grenzen:** het classificatiemodel is niet gecontroleerd op deze data, en met 200 momenten uit 20 afleveringen is het verschil met willekeurig niet hard (ongeveer ±7 procentpunt onzekerheid). Het is een aanwijzing, geen bewijs.

### Het patroon bij mezelf (PL1)

**Mijn patroon.** Bij een schoolopdracht maak ik meestal wel een plan, maar daar houd ik me vaak niet aan. Ik ga dan toch weer zelf uitzoeken wat ik moet doen, in plaats van één keer een plan te maken dat ik echt kan gebruiken. Zo improviseer ik steeds wat de volgende stap moet zijn.

**Hoe ik dat in dit project terugzie.** Bij Podcast to Reel had ik helemaal geen plan. Elke stap koos ik op basis van de vorige (zie hoofdstuk 1, de tijdlijn).
- *Wat het opleverde:* ik kon snel bijsturen. Toen views per aflevering niets zeiden, veranderde ik de vraag. Toen ChatGPT te duur was, maakte ik er een leraar van.
- *Wat het kostte:*
  - Ik begon aan route B (Qwen fijn-afstellen) zonder vooraf op te schrijven wat ik ervan verwachtte of wanneer ik zou stoppen. Daardoor gingen er een paar dagen (28 november – 1 december) in zitten voordat ik zag dat het niets opleverde.
  - Ik zette reels online voordat ik had bedacht hoe ik de titels controleer. De metingen in dit deel deed ik pas achteraf.
  - In mijn eerste advies noemde ik 1,80 "het hoogst" zonder te kijken hoe zeker dat was. Ook dat is improviseren: ik nam de eerste uitkomst over in plaats van vooraf te bepalen hoe ik vergelijk.

**Wat ik eruit haal.** Improviseren is niet alleen slecht: het past bij onderzoek waarbij je vooraf niet weet wat werkt. Het probleem is dat mijn plannen niet bruikbaar zijn, waardoor ik ze loslaat. Een groot plan aan het begin werkt voor mij niet. Een klein plan per stap wel.

**Mijn ontwikkelstap.** Voor elke grote stap schrijf ik drie regels op voordat ik begin:
1. wat ik verwacht dat eruit komt;
2. hoe ik meet of het gelukt is (bij een vergelijking: met een interval, niet alleen een gemiddelde);
3. wanneer ik stop of omschakel.

Na de stap kijk ik of het klopte en pas ik het plan voor de volgende stap aan. Zo blijf ik flexibel, maar improviseer ik niet meer blind.

**Hoe ik weet dat het werkt:** in sprint 5 van Leerpadzoeker heb ik bij elke learning story deze drie regels vooraf staan, en kan ik achteraf laten zien waar ik bijstuurde en waarom.

---

## 3. Wie wordt geraakt?
**AA3** (meerdere perspectieven, maatschappelijke en ethische gevolgen) · **PL2** (gerichte feedback uit verschillende bronnen)

| Wie | Voordeel | Nadeel | Wat ik nu doe |
|---|---|---|---|
| **Podcastmaker** | Meer bereik | Zijn video wordt zonder toestemming hergebruikt; views gaan naar mijn kanaal | Niets: mijn geposte reels noemen de maker niet en ik heb geen toestemming gevraagd |
| **Mensen in de clip** | – | Woorden uit context; een titel zegt iets wat zij niet zeiden (28% van de titels) | Ik bekijk de clip, maar controleer de titel niet systematisch |
| **Muzikanten** | – | Hun muziek wordt hergebruikt zonder vergoeding | Muziekfilter (CLAP) zit in de tool, standaard uit |
| **Kijkers** | Snel een goed moment, ondertitels (ook zonder geluid of voor doven en slechthorenden) | Misleidende titels; meer polariserende clips (hoofdstuk 2.3) | Ik kies zelf welke clips online gaan |
| **Gebruikers** (ik, mijn vrienden) | Veel minder werk; gratis en privé | Copyright-claims, strikes | Niets apart |
| **Samenleving** | Kleine podcasts kunnen ook clippen | Meer korte, emotionele content; minder werk voor menselijke editors | Ik kies zelf, er wordt niets automatisch gepost |

**De afweging.** Het kiezen en knippen vind ik verantwoord. Het risico zit in de laatste stap: posten, met een AI-titel, van de video van iemand anders.

Eerlijk is: wat ik vind dat zou moeten en wat ik doe, verschilt nog. Mijn twee geposte reels noemen de maker niet en ik heb geen toestemming gevraagd. Clipkanalen doen dit massaal zonder te vragen, en voor mij als gebruiker is het makkelijker om het ook niet te doen. Toch is de podcastmaker degene die er het minst aan heeft: zijn werk, mijn views.

De feedback van een vriend maakt die spanning groter: hij zag een verdienmodel in het posten van clips (zie hieronder). Als de tool gebruikt wordt om geld te verdienen met andermans podcasts, weegt het ontbreken van toestemming en bronvermelding zwaarder.

Wat ik vind dat de minimale regels zijn:

1. Een mens bekijkt elke clip en titel voordat hij online gaat.
2. Een titel moet kloppen met wat er gezegd wordt.
3. Bij zelfmoord, geweld of medische claims schrijft het model geen titel.
4. De maker wordt genoemd, met een link.
5. Het muziekfilter staat aan voordat een reel openbaar gaat.

[Mijn keuze over toestemming: bijv. "Ik post voortaan alleen clips van podcasts die clippen toestaan of waar ik toestemming voor heb" of "Ik gebruik de tool voorlopig alleen om te oefenen en post niet meer openbaar".]

### Perspectieven die ik heb opgehaald (PL2)

Ik heb vier mensen gevraagd naar de tool: een docent, een medestudent en twee vrienden zonder technische achtergrond, van wie er één de tool nu zelf gebruikt.

| Bron | Wat ze zeiden (samengevat) | Wat ik ermee doe |
|---|---|---|
| **Jasper**, medestudent | Maak er een explainer bij, dan is het voor docenten duidelijker wat er gebeurt. | [bijv. een explainer maken die stap voor stap laat zien hoe de ranker een moment kiest] |
| **David**, docent | Hoe ga je de explainer in je project verwerken? Tijdens de demo moeten de toeschouwers kunnen herleiden hoe het model werkt. | [bijv. de explainer in de app zelf: per moment laten zien waarom het gekozen is (score van de ranker, heatmap)] |
| **[Vriend 1]** | Ziet er mooi en handig uit; je kunt het waarschijnlijk aanbieden aan mensen om er geld mee te verdienen en zelf clips te posten. Alle opties staan er duidelijk bij, maar de UI kan mooier. | [bijv. UI van de opties verbeteren] — en: het verdienmodel raakt de toestemmingsvraag hierboven |
| **[Vriend 2]** | Mooi en handig. Kijk nu hoe andere mensen het kunnen gebruiken, het is zonde om het voor jezelf te houden. Downloaden en opzetten vanaf GitHub is te ingewikkeld voor iemand zonder technische ervaring. | [bijv. een eenvoudige installatie of een gehoste versie] |

[Welke van de twee vrienden gebruikt de tool nu zelf? Zet dat erbij.]

**Wat me opvalt:** de technische mensen vragen om **uitleg** (hoe werkt het model?), de niet-technische mensen om **gebruiksgemak** (mooier, makkelijker te installeren). Niemand begon over de rechten van de podcastmaker. Dat punt moest ik zelf inbrengen.

**Aangepast leerdoel:** [bijv. "Bij elk AI-onderdeel maak ik een explainer die een niet-technisch publiek kan volgen, en ik test die bij één technisch en één niet-technisch persoon."]

---

## 4. Advies
**AA4** (alternatieven wegen, risico's, onderbouwde aanbeveling)

### Besliskader: welk model kiest de momenten?

| Situatie | Advies | Waarom |
|---|---|---|
| Video **met** heatmap | **Eigen ranker + heatmap** (standaard) | Even goed als ChatGPT (2.1), gratis, ± 45 s, transcript blijft lokaal |
| Video **zonder** heatmap, belangrijk | ChatGPT, als de gebruiker dat bewust aanzet | Eigen ranker zonder heatmap scoort maar 1,15. ChatGPT kost ± $0,46 per aflevering en het transcript gaat naar OpenAI |
| Video zonder heatmap, test of privé | Eigen ranker, en de app zegt dat de voorstellen zwakker zijn | Gratis; de gebruiker weet wat hij krijgt |
| Fijn-afgestelde Qwen | **Niet** voor het kiezen | Lager dan de eigen ranker, veel meer werk en een GPU nodig |
| Titels | Model mag een **voorstel** doen; mens keurt goed | 28% misleidend (2.2) |

**Kosten per aflevering** (mediaan, uit mijn eigen gebruik):
- ChatGPT: 32.080 tokens in en 9.895 uit, bij $5 en $30 per miljoen tokens: **± $0,46**.
- Eigen ranker: **$0**, ± 45 seconden op mijn Mac.

### Risico's
1. **Kleine testset.** De intervallen zijn breed. Met meer testafleveringen kan de volgorde veranderen.
2. **Afhankelijk van de heatmap.** Zonder heatmap zijn de voorstellen zwak.
3. **"Goed" = "lijkt op wat clipkanalen kozen".** Daardoor neemt de ranker hun voorkeur voor polarisatie deels over.
4. **Misleidende titels** en **muziek**, zie hoofdstuk 2 en 3.
5. **Auteursrecht.** Ook zonder muziek blijft de video van de maker.

### Aanbeveling
> Gebruik de eigen ranker met heatmap als standaard: hij is even goed als ChatGPT, maar gratis en privé. Stop met het fijn-afstellen van Qwen voor het kiezen. Laat het taalmodel alleen titels **voorstellen**, en laat een mens elke clip, titel, muziekcheck en bronvermelding goedkeuren voordat iets online gaat.

**Wat dit advies veranderde ten opzichte van mijn eerste versie:** "scoort het hoogst" werd "even goed als ChatGPT", titels gaan niet meer automatisch mee, en de regels voor posten zijn erbij gekomen. Dat komt door de metingen in hoofdstuk 2 en de perspectieven in hoofdstuk 3.

### Volgende stappen in de tool

- de reel met de misleidende titel offline halen of aanpassen;
- bij elke reel opslaan of het muziekfilter aan stond;
- automatische bronvermelding (kanaal en link);
- het stijlvoorbeeld uit de titelprompt halen, en een controle dat de woorden van de titel in het fragment staan;
- een explainer in de app: per moment laten zien waarom het gekozen is (feedback Jasper en David, hoofdstuk 5);
- een eenvoudigere installatie voor mensen zonder technische ervaring (feedback vriend 2, hoofdstuk 5);
- de polarisatiemeting herhalen met een gecontroleerde steekproef.

---

## 5. Uitleg aan twee doelgroepen
**AA5** (communicatie afstemmen op doelgroepen met verschillende belangen) · **PL4** (initiatief, kennis delen, bijdragen aan de ontwikkeling van anderen)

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
| **Eigen ranker (standaard aan)** | Elk fragment krijgt een MiniLM-embedding (hele fragment, eerste en laatste 15 woorden) plus woordtellingen. Twee ridge-regressies voorspellen "wat zou ChatGPT kiezen" en "wat kijken mensen terug". Eindscore = percentiel van ChatGPT-kop + percentiel van de echte heatmap (of van de voorspelde, als er geen heatmap is). De top N die niet overlappen, wordt getoond. ± 45 s voor 3 uur podcast. | Eigen model, getraind door distillatie van GPT-5.5 + heatmap (zie hoofdstuk 1 en 2) |
| **Titel en beschrijving per moment** | De ranker geeft alleen scores. Het lokale, fijn-afgestelde Qwen 4B-model leest het fragment en schrijft een hook-titel en waarom het moment werkt. | Qwen 3.5 4B (MLX, lokaal); 28% van deze titels is misleidend (hoofdstuk 2.2) |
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

---

## Bijlagen
- `titelcontrole.csv`: alle 54 titels met oordeel.
- `pc-to-reel-AA4-advies.pdf`, `pc-to-reel-AA5-twee-doelgroepen.pdf`, `pc-to-reel-OR5-maatschappelijke-impact.pdf`: eerdere deelstukken.
- Code: `eval_finetune.py` (testopzet), `distill.py` (eigen ranker), `music_check.py` (muziekfilter), `describe.py` (titels).
