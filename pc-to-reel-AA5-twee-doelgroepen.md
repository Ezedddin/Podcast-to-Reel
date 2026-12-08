# AA5: Podcast to Reel uitgelegd aan twee doelgroepen

AA5 vraagt dat je je communicatie afstemt op verschillende doelgroepen. Hieronder staat dezelfde uitkomst (het advies uit `pc-to-reel-AA4-advies.md`) twee keer: technisch en niet-technisch.

---

## Versie A: technisch (voor een docent of developer)

**Doel:** laten zien dat de methode klopt en dat de keuze onderbouwd is.

> **Probleem.** Gegeven een podcastaflevering van 1–3 uur: kies de 10 momenten die een clipkanaal zou knippen.
>
> **Data.** 365 Shorts uit 100 afleveringen, gekoppeld aan de bron via het transcript, met views als label (≥100k = goed, <10k = slecht). Daarnaast negatieve voorbeelden: stukken die niemand knipte.
>
> **Methodes.**
> - **Eigen ranker (standaard in de tool):** ridge-regressie op MiniLM-embeddings en lexicale kenmerken van elk kandidaat-moment, gecombineerd met de heatmap. Getraind door distillatie: GPT-5.5 heeft één keer de trainingsafleveringen gescoord, en de ranker leert die scores en de heatmap na te doen. Bij een nieuwe aflevering is GPT niet meer nodig.
> - Vergeleken met: alleen de heatmap ("Most replayed"), GPT-5.5 zelf, en Qwen 3.5 (2B en 4B), fijn-afgesteld met LoRA in Colab en lokaal gedraaid met MLX.
>
> **Evaluatie.** 20 afleveringen die geen enkel model heeft gezien (gegroepeerde split per aflevering). Metric: echte clips geraakt in de top 10, gemiddeld per aflevering.
>
> | Methode | Score |
> |---|---:|
> | Willekeurig | 1,03 |
> | Eigen ranker + heatmap | 1,80 |
> | GPT-5.5 | 1,70 |
> | Qwen 4B | 1,10 |
>
> Verschillen kleiner dan ±0,3 zijn ruis.
>
> **Conclusie.** De eigen ranker met heatmap scoort het hoogst en is minstens zo goed als GPT, maar gratis en lokaal. Het zwakke punt is een video zonder heatmap: dan zakt de ranker naar 1,15. De fine-tuning levert met deze hoeveelheid data niets op. Het 2B-model maakte bovendien ongeldige JSON en onmogelijke tijden, die ik eruit filter.
>
> **Beperkingen.** De testset is klein. Het label meet virale populariteit en geen kwaliteit. En de heatmap ontbreekt bij 4 van de 20 afleveringen.

**Vragen die je deze persoon kunt stellen:**
- Is de evaluatie eerlijk opgezet?
- Mis je een methode of een metric?

---

## Versie B: niet-technisch (voor een podcastmaker of clipkanaal)

**Doel:** dat iemand zonder technische kennis snapt wat de tool doet en wat hij moet kiezen.

> Je hebt een podcast van twee uur, maar op TikTok en YouTube Shorts kijken mensen maar een minuut. Mijn tool zoekt automatisch de stukjes die het waard zijn om er een korte clip van te maken. Daarna maakt hij er een verticale video met ondertitels van.
>
> **Hoe weet de tool wat een goed stukje is?** Ik heb gekeken naar honderden clips die echte kanalen al hebben gemaakt, en welke daarvan veel views kregen. Daarna heb ik verschillende manieren getest om zulke stukjes te vinden.
>
> **Hoe kiest de tool?** Met een combinatie van twee dingen:
> - YouTube houdt bij welke stukken van een video mensen het vaakst terugkijken.
> - Een klein programma dat ik zelf heb getraind, leest wat er gezegd wordt en geeft elk stukje een cijfer.
>
> Ik heb dat vergeleken met ChatGPT, en mijn eigen programma deed het minstens zo goed. Het is gratis en je tekst gaat niet naar een ander bedrijf. Alleen bij nieuwe video's, waar YouTube nog niet weet wat mensen terugkijken, zijn de voorstellen minder goed.
>
> **Wat moet je zelf nog doen?** Altijd zelf even kijken voordat je iets post:
> - Klopt de context, of lijkt iemand nu iets anders te zeggen dan hij bedoelde?
> - Mag je de clip gebruiken van de maker?
> - Zit er geen muziek in? Muziek kan een copyright-claim opleveren.
>
> De tool doet een voorstel, maar jij beslist.

**Vragen die je deze persoon kunt stellen:**
- Snap je wat de tool doet?
- Zou je hem gebruiken?
- Wat is onduidelijk?

---

## Wat je verschillend doet per doelgroep

| | Technisch | Niet-technisch |
|---|---|---|
| Woorden | ridge-regressie, LoRA, ruis van ±0,3 | "een klein programma dat ik zelf heb getraind" |
| Cijfers | volledige tabel met scores | geen cijfers, alleen "net zo goed, maar gratis" |
| Focus | is de methode eerlijk en klopt de conclusie? | wat heb ik eraan en wat moet ik zelf doen? |
| Risico's | kleine testset, label meet populariteit | context, toestemming, muziek |
| Vorm | korte samenvatting van een onderzoek | een gesprek of korte uitleg met een voorbeeldclip |
