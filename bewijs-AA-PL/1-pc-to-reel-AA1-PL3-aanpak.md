# Podcast to Reel – AA1 + PL3: Aanpak en keerpunten

**AA1** (aanpak kiezen en bijstellen) · **PL3** (zelf sturen, kritisch en verantwoord AI-gebruik)

> **Context.** Podcast to Reel is mijn persoonlijke project (15 november – 7 december 2026): een tool die uit een lange podcast de beste momenten kiest en er verticale reels van maakt. Ik onderzocht welk model dat het beste doet (eigen ranker, ChatGPT, fijn-afgestelde Qwen), adviseerde welke route de tool moet gebruiken, en keek wie er geraakt wordt als de tool clips online zet.
>
> Dit is deel 1 van 5. Samen laten de delen alle subgoals van Analysing & Advising en Personal Leadership zien. Stukken tussen [vierkante haken] vul ik zelf in.

Ik had geen vast plan. Ik koos steeds een volgende stap op basis van wat de vorige liet zien. Hieronder per stap: wat ik wilde weten, welke keuze ik maakte en **waarom**, welke alternatieven er waren, wat eruit kwam en wat ik daarna besloot. Alle cijfers komen uit mijn eigen scripts; de eerste experimenten heb ik voor dit stuk opnieuw gedraaid.

### Overzicht

| Stap | Datum | Vraag | Uitkomst | Besluit |
|---|---|---|---|---|
| 1 | 15–20 nov | Welke data laat zien wat een goed clipmoment is? | 365 echte clips uit 100 afleveringen | Alleen "pure" clips gebruiken |
| 2 | 19–20 nov | Kan een model aan beeld, geluid of tekst zien welk moment geclipt wordt? | Nauwelijks (AUC 0,52–0,65) | Andere aanpak nodig |
| 3 | 21 nov | Kan een groot taalmodel het wel? | Ja: duidelijk beter dan willekeurig | ChatGPT als leraar gebruiken |
| 4 | 23–26 nov | Kan een klein, gratis model ChatGPT nadoen? | Ja, even goed (met heatmap) | Wordt de standaard |
| 5 | 28 nov – 1 dec | Kan een klein taalmodel het, als het fijn-afgesteld wordt? | Nee: slechter dan de eigen ranker | Gestopt voor het kiezen |
| 6 | 2–5 dec | Hoe maak ik er een bruikbare tool van? | Webapp, reels, muziekfilter, posten | Zie deel 2 (AA2 + PL1) en deel 3 (AA3 + PL2) |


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


### Stap 6: een bruikbare tool (2–5 december)

| Keuze | Waarom | Alternatief |
|---|---|---|
| Webapp met alleen de standaardbibliotheek van Python | Geen extra framework nodig; één gebruiker tegelijk | Flask of FastAPI |
| Reels: virtuele camera die het gezicht volgt, ondertitels per woord (Whisper) | Een verticale video moet de spreker in beeld houden; de meeste mensen kijken zonder geluid | Vaste uitsnede in het midden |
| Titels door het lokale 4B-model | Gratis en lokaal; de ranker geeft zelf geen titels | ChatGPT: kost geld per titel |
| Muziekfilter met **CLAP** (zero-shot) + muziekmarkeringen in het transcript | CLAP kende ik al uit stap 2 en heeft geen gelabelde muziekdata nodig; de markeringen zijn gratis en direct | Een eigen classifier trainen: daar had ik geen data voor |
| YouTube via de officiële API, TikTok/Instagram als export | TikTok en Instagram hebben geen open upload-API voor persoonlijke accounts | – |

Na het posten van twee reels zag ik problemen met titels en bronvermelding. Dat staat in deel 2 (AA2 + PL1) en deel 3 (AA3 + PL2).


### Hoe ik AI gebruikte (PL3)

Ik gebruikte AI bewust op drie verschillende manieren:
- **ChatGPT als leraar**, één keer per aflevering, niet in het eindproduct. Zo betaal ik niet per gebruiker en blijft het transcript lokaal.
- **Kleine lokale modellen in het product:** MiniLM (ranker), Qwen 4B (titels), CLAP (muziek), Whisper (transcript).
- **Een AI-assistent bij het programmeren.** De keuzes en het controleren deed ik zelf: elke route heb ik op dezelfde 20 apart gehouden afleveringen getest.

### Wat ik achteraf anders zou doen

- **Route B eerder klein testen.** Ik ben direct een volledige training gestart. Een proef met 3 afleveringen had laten zien dat het 1,5B-model het niet kon, en dat het 4B-model eerst ging "nadenken".
- **GPT-5.5 en Claude naast elkaar testen** voordat ik 98 afleveringen liet labelen. De leraar bepaalt wat alle kleinere modellen leren.
- Wél goed: de vaste testset van 20 afleveringen en de regel "kleiner dan 0,3 verschil is ruis". Daardoor kon ik de routes eerlijk vergelijken.

## Bijlagen

- `eval_finetune.py` (testopzet)
- `distill.py` (eigen ranker)
