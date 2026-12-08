# Podcast to Reel – AA4: Advies

**AA4** (alternatieven wegen, risico's, onderbouwde aanbeveling)

> **Context.** Podcast to Reel is mijn persoonlijke project (15 november – 7 december 2026): een tool die uit een lange podcast de beste momenten kiest en er verticale reels van maakt. Ik onderzocht welk model dat het beste doet (eigen ranker, ChatGPT, fijn-afgestelde Qwen), adviseerde welke route de tool moet gebruiken, en keek wie er geraakt wordt als de tool clips online zet.
>
> Dit is deel 4 van 5. Samen laten de delen alle subgoals van Analysing & Advising en Personal Leadership zien. Stukken tussen [vierkante haken] vul ik zelf in.

### Besliskader: welk model kiest de momenten?

| Situatie | Advies | Waarom |
|---|---|---|
| Video **met** heatmap | **Eigen ranker + heatmap** (standaard) | Even goed als ChatGPT (deel 2, 2.1), gratis, ± 45 s, transcript blijft lokaal |
| Video **zonder** heatmap, belangrijk | ChatGPT, als de gebruiker dat bewust aanzet | Eigen ranker zonder heatmap scoort maar 1,15. ChatGPT kost ± $0,46 per aflevering en het transcript gaat naar OpenAI |
| Video zonder heatmap, test of privé | Eigen ranker, en de app zegt dat de voorstellen zwakker zijn | Gratis; de gebruiker weet wat hij krijgt |
| Fijn-afgestelde Qwen | **Niet** voor het kiezen | Lager dan de eigen ranker, veel meer werk en een GPU nodig |
| Titels | Model mag een **voorstel** doen; mens keurt goed | 28% misleidend (deel 2, 2.2) |

**Kosten per aflevering** (mediaan, uit mijn eigen gebruik):
- ChatGPT: 32.080 tokens in en 9.895 uit, bij $5 en $30 per miljoen tokens: **± $0,46**.
- Eigen ranker: **$0**, ± 45 seconden op mijn Mac.

### Risico's
1. **Kleine testset.** De intervallen zijn breed. Met meer testafleveringen kan de volgorde veranderen.
2. **Afhankelijk van de heatmap.** Zonder heatmap zijn de voorstellen zwak.
3. **"Goed" = "lijkt op wat clipkanalen kozen".** Daardoor neemt de ranker hun voorkeur voor polarisatie deels over.
4. **Misleidende titels** en **muziek**, zie deel 2 (AA2 + PL1) en deel 3 (AA3 + PL2).
5. **Auteursrecht.** Ook zonder muziek blijft de video van de maker.

### Aanbeveling
> Gebruik de eigen ranker met heatmap als standaard: hij is even goed als ChatGPT, maar gratis en privé. Stop met het fijn-afstellen van Qwen voor het kiezen. Laat het taalmodel alleen titels **voorstellen**, en laat een mens elke clip, titel, muziekcheck en bronvermelding goedkeuren voordat iets online gaat.

**Wat dit advies veranderde ten opzichte van mijn eerste versie:** "scoort het hoogst" werd "even goed als ChatGPT", titels gaan niet meer automatisch mee, en de regels voor posten zijn erbij gekomen. Dat komt door de metingen in deel 2 (AA2 + PL1) en de perspectieven in deel 3 (AA3 + PL2).

### Volgende stappen in de tool

- de reel met de misleidende titel offline halen of aanpassen;
- bij elke reel opslaan of het muziekfilter aan stond;
- automatische bronvermelding (kanaal en link);
- het stijlvoorbeeld uit de titelprompt halen, en een controle dat de woorden van de titel in het fragment staan;
- een explainer in de app: per moment laten zien waarom het gekozen is (feedback Jasper en David, deel 5 (AA5 + PL4));
- een eenvoudigere installatie voor mensen zonder technische ervaring (feedback vriend 2, deel 5 (AA5 + PL4));
- de polarisatiemeting herhalen met een gecontroleerde steekproef.

## Bijlagen

- `pc-to-reel-AA4-advies.pdf` (eerste versie van het advies)
