# What worked and what did not

Notes from building an inspection system for bottles, metal nuts and screws (MVTec AD). Unless noted, the numbers come from the half of the test set that was not used to choose settings.

## What worked

**Learning only from good parts.** Factories have many photos of good parts and few of defects. PatchCore needs only the good ones, and it separated good from defective almost perfectly (image AUROC 97 to 100). A general detector that was given text prompts such as "scratch. crack. dent." (Grounding DINO) stayed near chance level: 52 to 64.

**Letting SAM 2 sharpen the outlines, sometimes.** On metal nuts the pixel F1 rose from 83.8 to 93.0, because SAM 2 follows the real edges of a part. On bottles it rose from 72.8 to 76.3. On screws almost nothing changed (34.7 to 35.4).

**Keeping the decision in code.** The vision model says what it sees. Written rules turn that into a severity and an action. The same defect always gets the same verdict, and every verdict names the rule behind it.

**Measuring instead of asking.** The vision model kept calling large breaks in bottles "small". The outline already measures the size, so names that do not fit the measured size are now ruled out before the model answers. For upside-down nuts, size alone leaves only one possible name: 12 of the 34 correctly named nuts were decided this way, not by the model.

## What did not work

**Screws.** Their defects cover a tiny part of the photo. PatchCore missed 6 of 61 defective screws, the outlines are poor, and only 26 of 61 got the right name. The model mostly confuses thread damage with scratches on the neck.

**SAM 2 on large bottle breaks.** The overlap with the true area (IoU) fell from 64.8 to 51.8.

**Trusting the vision model's names.** My first version accepted flagged parts when the named defect sounded harmless. That let 27 of 141 defective parts through, for example bent nuts that were called scratched. Now a flagged part is always rejected or sent to a person, and 6 get through, all of them screws that PatchCore never flagged. The cost is more work for people: 37 of the 141 defective parts and 3 of the 42 good ones go to review. I made this change after seeing results on these photos, so a fair test of it would need new ones.

**The agent did not make the results better.** I tried it on 18 photos, 13 of them flagged:

| Language model | Finished alone | First decision followed the rules | Time per flagged photo |
|---|---|---|---|
| llama3.2 | 11 of 13 | 6 of 13 | about 75 seconds |
| qwen3:4b | 13 of 13 | 11 of 13 | about 4 minutes |

Always answering "reject" would have been right in 10 of 13. The agent named defects no better than the fixed pipeline, and it was many times slower. When the steps are always the same, a fixed pipeline is the better design. The agent stays as an option in the web page.

**FAISS on a Mac.** The library for similarity search crashed next to PyTorch, because each brings its own copy of OpenMP. With about 300 photos, a plain NumPy dot product gives the same exact answer, so I removed FAISS.

## What I would try next

1. Inspect screws in larger, overlapping tiles, so that small defects are not lost when the photo is shrunk to 256x256.
2. Test on photos from another source, to see how much depends on this dataset's lighting and background.
3. Compare with a detector trained on labelled defects, to see what learning only from good parts costs.
