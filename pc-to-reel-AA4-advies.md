# Advies: hoe kies je automatisch de beste momenten uit een podcast?

**Project:** Podcast to Reel (persoonlijk project)
**Voor wie:** iemand die van lange podcasts korte clips (Shorts/Reels) wil maken, zoals een podcastmaker of een clipkanaal
**Vraag:** welk model moet de tool gebruiken om de momenten te ranken die het waard zijn om te clippen?

---

## 1. Wat heb ik vergeleken?

De tool gebruikt standaard mijn **eigen ranker**. Om te laten zien dat dat de juiste keuze is, heb ik hem vergeleken met de alternatieven.

| Methode | Hoe het werkt | Kosten per aflevering | Draait waar |
|---|---|---|---|
| **Willekeurig** | 10 willekeurige momenten (ondergrens) | gratis | – |
| **Heatmap** | YouTube's "Most replayed"-grafiek: wat kijkers het vaakst terugkijken | gratis | – |
| **Eigen ranker** | Klein model (ridge-regressie op tekstkenmerken van het transcript) dat elk mogelijk moment een score geeft | gratis | lokaal |
| **Eigen ranker + heatmap** | De score van de ranker gecombineerd met de heatmap. **Dit gebruikt de tool standaard.** | gratis | lokaal |
| **ChatGPT** | Een groot taalmodel (GPT-5.5) leest het hele transcript en kiest de momenten | één API-aanroep met het hele transcript | externe API |
| **Fijn-afgesteld taalmodel** | Qwen 3.5 (2B en 4B), zelf getraind in Colab | gratis na training | lokaal (MLX) |

**Hoe de eigen ranker is getraind:** ik heb ChatGPT één keer gebruikt om trainingsdata te maken. ChatGPT scoorde de momenten van de trainingsafleveringen, en mijn ranker heeft geleerd die scores en de heatmap na te doen (distillatie). Daarna draait de ranker zelfstandig: bij een nieuwe aflevering is ChatGPT niet meer nodig.

## 2. Hoe heb ik getest?

- **Dataset:** 365 echte Shorts die clipkanalen uit 100 afleveringen hebben geknipt, met hun views.
- **Testset:** 20 afleveringen waar géén enkel model op is getraind, zoals een nieuwe podcast later.
- **Score:** hoeveel van de 10 gekozen momenten overlappen met een clip die een echt kanaal ook heeft gemaakt, gemiddeld per aflevering.
- **Let op:** met 20 afleveringen is een verschil kleiner dan ongeveer 0,3 ruis.

## 3. Resultaten

| Methode | Echte clips geraakt (van 10) | |
|---|---:|---|
| Fijn-afgesteld Qwen 2B | 0,70 | slechter dan willekeurig |
| Willekeurig | 1,03 | ondergrens |
| Fijn-afgesteld Qwen 4B | 1,10 | ongeveer willekeurig |
| Eigen ranker (zonder heatmap) | 1,15 | |
| Fijn-afgesteld Qwen 4B + heatmap | 1,35 | |
| Heatmap | 1,62 | alleen bij 16 van de 20 afleveringen beschikbaar |
| ChatGPT + heatmap | 1,65 | |
| ChatGPT | 1,70 | |
| **Eigen ranker + heatmap** | **1,80** | **beste score; standaard in de tool** |

## 4. Afweging

- **Kwaliteit.** De eigen ranker met heatmap scoort het hoogst (1,80). ChatGPT haalt 1,70; dat verschil valt binnen de ruis, dus ze zijn ongeveer even goed. Mijn eigen ranker hoeft dus niet onder te doen voor een groot taalmodel.
- **Kosten.** De eigen ranker is gratis. ChatGPT zou bij elke nieuwe aflevering een API-aanroep kosten met het hele transcript; een aflevering van twee uur is ongeveer 40.000 tokens.
- **Privacy en afhankelijkheid.** De eigen ranker draait lokaal: het transcript gaat niet naar een extern bedrijf, en de tool blijft werken als een API verandert of duurder wordt.
- **Zwak punt: zonder heatmap.** Nieuwe of kleine video's hebben vaak nog geen "Most replayed"-grafiek. Zonder heatmap zakt de eigen ranker naar 1,15, net boven willekeurig. De ranker leunt dus sterk op de heatmap.
- **Fijn-afgestelde Qwen-modellen.** Die zijn het (nog) niet waard: het 2B-model scoort slechter dan willekeurig, en het 4B-model is zonder heatmap niet beter dan willekeurig. Het trainen vraagt wel een GPU (Colab) en veel werk.

## 5. Risico's

1. **Kleine testset.** 20 afleveringen is weinig, dus de volgorde van de top 3 kan bij een andere testset anders uitvallen.
2. **Afhankelijk van de heatmap.** Bij video's zonder heatmap zijn de voorstellen veel zwakker.
3. **"Goed" betekent hier "lijkt op wat clipkanalen kozen".** Dat is niet hetzelfde als "een goede clip". Een moment dat geen kanaal heeft geknipt, kan ook goed zijn.
4. **Views zijn geen kwaliteit.** De dataset beloont wat viraal ging. Daardoor kan de tool een voorkeur krijgen voor boze of polariserende momenten, zoals in de debatvideo's.
5. **Auteursrecht en context.** Clips van andermans podcast posten mag niet zomaar. Ook kan een kort fragment iemands woorden uit hun context halen.
6. **Muziek.** Muziek in een clip kan een copyright-claim opleveren. De tool filtert momenten met muziek eruit, maar dat filter is optioneel omdat het 1–2 minuten per aflevering kost.

## 6. Advies

> **Gebruik de eigen ranker + heatmap, zoals de tool nu standaard doet.** Hij scoort het hoogst, is gratis, draait lokaal en stuurt geen transcript naar een extern bedrijf.
>
> **Wees voorzichtig bij video's zonder heatmap.** Daar zijn de voorstellen zwak. Laat de gebruiker dat zien in de app, of maak het mogelijk om in dat geval zelf een extra model zoals ChatGPT aan te zetten. Dat kost wel geld en het transcript gaat naar een extern bedrijf.
>
> **Stop voorlopig met het fijn-afstellen van Qwen.** Het kost veel tijd en levert op dit moment niets op.
>
> **Laat een mens altijd de laatste keuze maken** voordat een clip online gaat: over context, toestemming van de maker en muziek. De tool stelt voor, de mens beslist.

Met meer testafleveringen zou het verschil tussen de eigen ranker en de alternatieven betrouwbaarder te meten zijn. Daarom kan dit advies later veranderen.
