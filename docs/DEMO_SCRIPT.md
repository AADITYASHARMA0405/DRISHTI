# DRISHTI – live demo script (about 5 minutes)

## Before the examiners arrive (5 minutes)
1. Plug in the charger. Close Docker, OneDrive, and other heavy apps.
2. Double-click **`start_demo.bat`** in `D:\ANN\drishti`. Wait for the browser to open
   (about 30–60 seconds while the models load). Internet is **not** needed.
3. Do one practice search so everything is warmed up.
4. If the browser does not open by itself, go to **http://127.0.0.1:7860**.

## 1. The problem (30 seconds – say this)
> "When a crime or a missing-person case happens, police often only have a witness's words: *a man in a
> black jacket and blue jeans*. Searching hours of CCTV by hand is slow. DRISHTI searches the camera
> images from the description. Two things make this hard in India: witnesses make mistakes, and they
> describe people in Hindi or Kannada, often typed in English letters."

## 2. Basic search (1 minute)
* Click **Random test example**. A real description from the test set appears; the system has never seen
  this person.
* Point at the two rows of results: **DRISHTI (ours)** on top, **Baseline** below. Green ticks mark the
  correct person, and the line above shows the **rank of the correct person** for each model.
* Point at the search time (about 10 milliseconds over 1,000 images).
> "Faces are never used – it matches on clothing and appearance only."

## 3. Witness mistakes (1½ minutes) – the main idea
* Keep the same example. Choose **Get details wrong**, set **How many mistakes = 3**, press **Search**.
* Read the damaged description aloud (the system shows it), e.g. *blue jeans → grey jeans*.
* Compare the ranks: ours usually keeps the correct person higher than the baseline.
* Try **Leave details out** as well.
> "Real witnesses forget details, say 'dark' instead of 'navy', or get a colour wrong. We trained the model
> on simulated witness mistakes. On descriptions with three wrong details our model finds the right person
> first 29.5% of the time against 25.4% for the standard model – and it is also better on correct
> descriptions (61.5% vs 59.4%), above the ~60% published for this dataset."

## 4. Hindi and Kannada (1 minute)
* Set Mistakes back to **None**. With an example loaded, switch **Language** to **Hindi** – the same
  description appears in Hindi. Search. Then try **Hindi (romanized)** and **Kannada**.
* Point at the line that says how DRISHTI read it (directly, or translated first) and the English
  translation the baseline used.
> "Simply translating to English loses a quarter of the clothing words – *kurta* became *robe*, *dupatta*
> became *sweater*. So we trained an Indian-language encoder (Google's MuRIL) to understand Hindi and
> Kannada directly."

## 5. Your own description (30 seconds)
Type something like *"a woman in a white top and black trousers carrying a red bag"* and search. (No green
ticks here – the system cannot know who you meant.)

## 6. Close (30 seconds)
> "Results are a shortlist for a human to check, never an automatic identification. Next steps are our own
> Indian dataset (Indic-PEDES – tools are ready, recording needs ethics approval) and searching video."

## Numbers to remember
| | Baseline | DRISHTI (ours) |
|---|---|---|
| Correct description, top result right | 59.4% | **61.5%** |
| 3 wrong details | 25.4% | **29.5%** |
| 3 details left out | 27.3% | **31.8%** |
| Hindi / Kannada (translated) | 52.8% / 49.8% | **55.5% / 53.0%** |
| Search time | – | ~10 ms for 1,000 images |

## If something goes wrong
* **Window closed / browser closed:** double-click `start_demo.bat` again.
* **Very slow first search:** normal – the models load on first use. Search again.
* **Hindi/Kannada slow (1–2 s):** that is the translation step; English is instant.
