# Podcast to Reel – AA2 + PL1: Kritisch op mijn eigen uitkomst

**AA2** (bronnen, AI-uitkomst, probleemstelling en eigen aannames bevragen) · **PL1** (patronen in mijn eigen handelen)

> **Context.** Podcast to Reel is mijn persoonlijke project (15 november – 7 december 2026): een tool die uit een lange podcast de beste momenten kiest en er verticale reels van maakt. Ik onderzocht welk model dat het beste doet (eigen ranker, ChatGPT, fijn-afgestelde Qwen), adviseerde welke route de tool moet gebruiken, en keek wie er geraakt wordt als de tool clips online zet.
>
> Dit is deel 2 van 5. Samen laten de delen alle subgoals van Analysing & Advising en Personal Leadership zien. Stukken tussen [vierkante haken] vul ik zelf in.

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

**Hoe ik dat in dit project terugzie.** Bij Podcast to Reel had ik helemaal geen plan. Elke stap koos ik op basis van de vorige (zie deel 1 (AA1 + PL3), de tijdlijn).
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

## Bijlagen

- `titelcontrole.csv` (alle 54 titels met oordeel)
- `eval_finetune.py` (testopzet)
- `describe.py` (titelprompt)
