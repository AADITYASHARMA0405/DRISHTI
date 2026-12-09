# DRISHTI – live demo script (about 7 minutes)

## Before the examiners arrive (5 minutes)
1. Plug in the charger. Close Docker, OneDrive, and other heavy apps.
2. Double-click **`start_demo.bat`** in `D:\ANN\drishti`. It opens two things:
   * the **project website** straight away (`website\index.html`), which you present from first;
   * the **live demo** in a new browser tab after about 1½–2 minutes, once the models load and warm up.
   Internet is **not** needed for either.
3. In the demo tab, press **Random test example** once so everything is warm.
4. Go back to the website tab and scroll to the top.
5. If the demo tab does not open by itself, go to **http://127.0.0.1:7860**. Keep the black window open.

## 1. The story, on the website (1½ minutes)
* **Opening screen:** let the search animation play once.
  > "A witness's words go in, 1,000 camera images are ranked, and the right person comes into focus.
  > This is a real test description, and those are our model's real results."
* Scroll to **"A witness never says person 4082"**:
  > "Police often have only a witness's words. Witnesses make mistakes, and in India they often describe
  > people in Hindi or Kannada, typed in English letters. Published models ignore both."
* Scroll to **How it works**: describe, read, rank. *"A shortlist for a human, never an identification.
  Faces are never used."*
* Click **Open the live demo**, or switch to the demo tab.

## 2. Basic search, live (1 minute)
* Click **Random test example**. A real test description appears; the system has never seen this person.
* Point at the two rows: **DRISHTI (ours)** on top, **Baseline** below. "✓ correct person" marks the right
  person, and the line above shows the **rank of the correct person** for each model.
* Point at the search time (tens of milliseconds over 1,000 images).

## 3. Witness mistakes, live (1½ minutes) – the main idea
* Keep the same example. Choose **Get details wrong**, set **How many mistakes = 3**, press **Search**.
* Read the damaged description aloud (it is shown), e.g. *black shoes → grey shoes*.
* Compare the ranks. Try **Leave details out** as well.
* **If the baseline wins on this example**, say: *"On any single description either model can win – over
  2,000 test descriptions ours wins"*, and press **Random test example** again.
  > "We trained the model on simulated witness mistakes. With three wrong details it finds the right person
  > first 29.5% of the time against 25.4% for the standard model, and it is also better on correct
  > descriptions: 61.5% vs 59.4%, above the ~60% published for this dataset."

## 4. Hindi and Kannada, live (1 minute)
* Set Mistakes back to **None**. With an example loaded, switch **Language** to **Hindi** – the same
  description appears in Hindi. Search. Then try **Kannada (romanized)**.
* Point at the line *"DRISHTI reads the Hindi/Kannada directly"* and at the English translation the
  baseline needed, with its time (~3 seconds) against DRISHTI's search time (tens of milliseconds).
  > "Translating to English is slow and loses clothing words – *kurta* became *robe*. We trained Google's
  > Indian-language model MuRIL to read Hindi and Kannada directly: 62% top-1 in Hindi and 58% in Kannada,
  > against 56% and 53% when translating first."

## 5. Your own description (30 seconds)
Type something like *"a woman in a white top and black trousers carrying a red bag"* or *"a man in a dark
blue down coat riding a yellow bike"* and press Enter. (No ✓ here – the system cannot know who you meant.)
* **Describe clothes that exist in this footage** (coats, jackets, jeans, backpacks, bikes): the 1,000 images
  are winter street scenes from RSTPReid. *"A girl in a red kurta"* returns women in long red coats – the
  closest match, which is correct behaviour. If asked: *"There are no kurtas in this public dataset; Indian
  clothing is exactly why we are building Indic-PEDES."*

## 6. Real CCTV footage (1 minute) – "what if the person is not in your dataset?"
* Open the **Search your own footage** tab and press **Load sample CCTV clips** (instant: 227 people from
  three public CCTV-style videos – a shopping street, a street at night seen from above, a railway station).
  > "In real use the police load their own footage. DRISHTI finds every person, follows them through the
  > video, pixelates faces, and makes them searchable. Nothing about this footage was used in training."
* Type *"A man in a green hoodie with a yellow bag across his body and blue jeans"* → he is **#1**, with the
  clip and the time he was seen. Then in **Hindi**: *हरे रंग की हुडी, नीली जींस और पीले बैग वाला आदमी* → **#1**.
  Other good ones: *"a woman in a light blue jacket carrying a black handbag"*, *"a man wearing an orange
  sweater and dark trousers"*.
* To show an upload live, drag in any video or photo and press **Index uploaded footage** (about 1 second
  per second of video). A 20-second clip takes about 20 seconds.
* If asked how well it works: *"On 12 witness-style descriptions of people in these clips, the right person
  came first 11 times, including Hindi, Kannada and a description with a wrong detail."*

## 7. Close, on the website (30 seconds)
Switch back to the website and scroll to **The evidence** (bars) and **An honest check**.
> "Results are a shortlist for a human to check, never an identification. We also report our control:
> averaging two standard models helps on correct descriptions but not on mistaken ones – the mistake training
> is what adds the tolerance. Next: our own Indian dataset, Indic-PEDES – the tools are ready, recording
> needs ethics approval – and live camera streams."

## Numbers to remember
| | Baseline | DRISHTI (ours) |
|---|---|---|
| Correct description, top result right | 59.4% | **61.5%** |
| 3 wrong details | 25.4% | **29.5%** |
| 3 details left out | 27.3% | **31.8%** |
| Hindi / Kannada (baseline translates; ours reads directly) | 52.8% / 49.8% | **62.4% / 58.4%** |
| Hindi / Kannada in English letters | 52.9% / 48.6% | **61.6% / 56.4%** |
| Search time | – | tens of ms for 1,000 images; translation adds ~3 s for the baseline |
| Real CCTV clips (12 descriptions, 227 people) | – | right person **#1 in 11 of 12** |
| Indexing new video | – | about real time (20 s clip → 20 s) |

## If something goes wrong
* **The demo never opens:** wait 2 minutes, then go to http://127.0.0.1:7860. If the black window shows an
  error, close it and double-click `start_demo.bat` again.
* **The demo will not start at all:** present from the website – its mistake and language chapters show
  the final models' real results for a test example, with the same numbers.
* **Window closed / browser closed:** double-click `start_demo.bat` again.
* **"Load sample CCTV clips" says no clips:** the videos live in `D:\ANN\test_footage`; upload any video instead.
* **Hindi/Kannada takes ~3 s:** that is the *baseline's* translation step; DRISHTI's own time is shown separately.
