# Guide to the two Colab notebooks: evaluation and prediction

> **Archive/reference boundary (29 November 2026):** Historical guide to earlier Colab tooling. Its notebook paths, head, taxonomy, optional pacing/object/pose features and inability-to-resume statements are not current v3 application specifications. Some underlying notebooks are unhydrated LFS pointers; do not quote their old outputs as current accuracy. [Current project](../README.md) · [Reproduction](REPRODUCIBILITY.md) · [Exploration index](EXPLORATION_INDEX.md).

This guide explains what the two notebooks do, how to run them, what they produce, and how to read the results. It is written so that someone who has not seen the code can follow it. Key terms are explained in Section 2, and you can come back to that section whenever a word is unfamiliar.

## 1. The two notebooks in one minute

- **`chimpact_evaluate_colab.ipynb` (the evaluation notebook)** measures how good the trained chimpanzee behaviour model is. It tests the model on ChimpACT video clips that the model did not train on, compares its answers with the human labels, and reports scores. Use this notebook for numbers you want to quote.
- **`chimp_predict_colab.ipynb` (the prediction notebook)** uses the model on video clips. It shows what the model thinks each chimpanzee is doing, groups those behaviours into your project's ethogram categories, and adds three experimental extras: a pacing check, a check for objects near the chimps, and an optional pose drawing. Use this notebook for demonstrations. A prediction on a clip is not a measurement of how accurate the model is.

Both notebooks run on Google Colab with a GPU. Both read the ChimpACT videos from the shared Google Drive folder that your friend shared with you, and both save their results back into that same folder. Neither saves anything to a folder in your own My Drive.

## 2. Key terms in plain English

- **ChimpACT:** a public dataset of 163 video clips of chimpanzees at Leipzig Zoo (recorded 2015 to 2018, a group of more than 20 chimps, with a focus on one young male called Azibo). Humans drew a box around each chimp and labelled what each chimp was doing, using a list of 23 behaviours such as moving, resting and eating. Note that your project's name is also "ChimpACT", which can confuse people; say "the ChimpACT dataset" when you mean the data.
- **PriVi:** a video model that Meta's V-JEPA design was further trained on about 424 hours of primate video, without any labels. It has learned what primate movement looks like.
- **Backbone (frozen):** the PriVi model used as a feature extractor. "Frozen" means it is never changed. It turns a short video clip into a long list of numbers that describe the clip.
- **Token:** one chunk of that list. For one clip the backbone produces 1,568 tokens (8 steps in time, times 14 by 14 positions in the picture), and each token is 1,024 numbers long.
- **Head:** a very small neural network (about 0.22 million parameters) that reads the tokens and produces one score per behaviour. The head is the only part that was trained. Your friend trained it for one epoch (one pass over the training data, 5,580 steps).
- **Checkpoint:** a saved file of a trained model. The head checkpoint is a small file (about 2.7 MB) named `head-head0-epoch01.00.pth.tar`. The backbone checkpoint is a large file (2.5 GB) downloaded from Hugging Face.
- **Behaviour labels (23):** the behaviours the model outputs scores for. Seven very rare ones were left out of training (aggressing, losing object, taking object, being begged from, displaying, begging, erection), so **16 behaviours are actually trained** and only those are reported.
- **Multi-label and probability:** a chimp can do several things at once (for example moving and carrying), so each behaviour gets its own probability between 0 and 1. The probabilities do not add up to 1.
- **Crop:** a chimp's box, enlarged by 25 percent, cut out of 16 video frames and resized to 224 by 224 pixels. The model always looks at one chimp at a time.
- **Window:** one 16-frame clip. Frames are taken every 4th frame, so a window spans 64 video frames, which is about 2.5 seconds if the video runs at 25 frames per second. That frame rate is an assumption based on ChimpACT; the code scales the step for other frame rates.
- **Ethogram:** a catalogue of behaviours. Yours has five categories: locomotion, resting, feeding, object manipulation and social (plus stereotypic pacing, which comes from a separate rule, see Section 6).
- **Detector:** a program that finds chimps in a picture and draws boxes around them. In ChimpACT the boxes were drawn by humans. On your own clips the notebook uses a detector called OWL-ViT.
- **Track:** the same chimp followed from window to window. Track numbers are approximate. A chimp that leaves the picture and comes back usually gets a new number, so eight tracks does not mean eight chimps.
- **Average precision (AP):** how well the model ranks the clips that show a behaviour above the clips that do not. 1.0 is perfect. It needs no cut-off value.
- **mAP:** the mean of AP over many behaviours.
- **Prevalence:** the share of examples that show a behaviour. A model that just guesses scores an AP roughly equal to the prevalence, which makes prevalence a useful "guessing baseline".
- **Threshold, F1 and balanced accuracy:** if you call a behaviour "present" whenever its probability is at least 0.5, you can count hits and misses. F1 combines precision and recall. Balanced accuracy averages the hit rate for present and for absent examples, and a value of 0.5 means chance.
- **Held-out:** clips the model never trained on.
- **Zoochosis:** Born Free's term for repetitive abnormal behaviour in captive animals. Scientific papers usually say "stereotypic" or "abnormal" behaviour.

## 3. How the model works, step by step

This is the same for both notebooks.

1. **Find a chimp.** In evaluation, the box comes from the human labels. In prediction, a detector finds it (or you tell the notebook to use the whole frame).
2. **Cut out a clip.** Take 16 frames around the moment of interest, crop the chimp (box plus 25 percent), shrink the short side to 256 pixels, cut the centre 224 by 224 pixels, and normalise the colours the way the model expects.
3. **Run the frozen backbone.** It outputs the 1,568 tokens of 1,024 numbers.
4. **Run the head.** It turns the tokens into one probability per behaviour.
5. **Use the probabilities.** Evaluation compares them with the human labels. Prediction reports the top three behaviours, the ethogram category, and activity budgets (the share of time spent in each category).

What is reused and what is yours: the dataset (Ma et al., 2023), the backbone (Mueller et al., 2026, built on V-JEPA by Bardes et al., 2024), and the head training were done outside these notebooks. The converter that turns ChimpACT's labels into the format PriVi reads (`privi/preprocessing/chimpact.py`), the two notebooks, and the ethogram, pacing, object and pose cells are your team's tooling.

## 4. Before you run either notebook

1. **Choose a GPU.** In Colab: Runtime, then Change runtime type, then T4 GPU.
2. **Add a shortcut to the shared folder.** Open the Drive link your friend sent (the `ChimpACT_release_v1` folder), then choose Organize, then Add shortcut, then My Drive. Colab can only see shared folders through a shortcut. The shortcut is just a link and stores nothing in your own Drive.
3. **Make sure you can write to that folder.** You need Editor access. Both notebooks test this at the start so that you find out in seconds, not after a long run.
4. **Have these files on your computer:**
   - The project zip `AAI3001-CV-DL-Project-chimpact-testout.zip`. It is small (about 0.8 MB) and holds code, settings and label files only. If an upload of your own project folder fails because it is too big, use this small zip instead.
   - The head checkpoint from your friend. Browsers sometimes rename it to `head-head0-epoch01_00_pth.tar`. That is fine, the notebooks fix the name.
   - For the prediction notebook only: any clips you want to test.
5. **Keep the browser tab open.** Neither notebook can resume after a disconnect.
6. **No GitHub token is needed.** The code comes from the zip.

The 2.5 GB backbone is downloaded from Hugging Face in each new Colab session, which takes a few minutes. It is not saved to Drive.

## 5. The evaluation notebook (`chimpact_evaluate_colab.ipynb`)

### 5.1 What it tests

It runs the repository's own evaluation mode on ChimpACT's validation clips (and optionally the test clips), then adds F1 and balanced accuracy, and compares every behaviour with its prevalence. Nothing is trained: the backbone and head are only read.

The data splits are:

- Train: 127 clips, 44,644 chimp samples (not used here).
- Validation: 17 clips, 5,620 chimp samples.
- Test: 19 clips, 5,997 chimp samples.

A sample is one chimp in one human-labelled frame.

### 5.2 How to run it

Run the cells from the top. Each section has a short heading. This is what happens in each:

1. **Settings.** Four things to know. `SHARED_FOLDER` is the path of your shortcut. `RESULTS_DIR` is where results are saved, inside the shared folder. `EVAL_SPLITS` chooses `["val"]`, `["test"]` or both. `EVAL_EVERY_NTH` chooses how much to evaluate: 1 means every labelled frame and is the real evaluation; 5 means a quick check on a fifth of the data, which is only a sanity check and not a final result.
2. **GPU, Drive and code.** Checks the GPU, connects Drive, checks that the shared folder is visible and writable, asks you to upload the project zip, and installs packages.
3. **Model files.** Downloads the backbone. Finds or asks for the head checkpoint, copies it under the exact name the evaluator needs, and checks it. The check reads the number of training steps stored in the file. The full-data head must show 5,580 steps, which is one epoch over 44,644 samples at batch size 8. Any other number means a debug or partial checkpoint.
4. **Label files and videos.** Builds label files for the chosen splits and copies only the videos they need from Drive to the Colab disk (17 for validation, 19 for test), because reading from Drive directly is slow.
5. **Evaluation setup.** Adds a few lines to the Colab copy of the repository's evaluator so that the raw scores are saved (needed for F1 and balanced accuracy). Your GitHub is not touched. It also writes the settings file that points the evaluator at your checkpoint and splits.
6. **Run the evaluation.** Runs the repository's evaluation. It prints progress. It probably takes 20 to 30 minutes per split on a T4 (an estimate). Do not close the tab.
7. **Official mAP results.** Shows a table of the repository's mAP scores.
8. **Per-behaviour results.** Shows, for each of the 16 trained behaviours, the number of examples, prevalence, AP, AP divided by prevalence, F1 at 0.5, balanced accuracy at 0.5, and a chart.
9. **Save.** Copies the tables and raw files to the shared folder.

Recommended order: run once with `EVAL_EVERY_NTH = 5` to check that everything works, then set it to 1 and run again for the real numbers. Add `"test"` to `EVAL_SPLITS` only if you want a second confirmation; it roughly doubles the time.

### 5.3 What it saves

Everything goes into the `eval_results` folder inside the shared folder, in a sub-folder named after the run (a quick check with a different `EVAL_EVERY_NTH` gets a name ending `_every5`, so it can never overwrite a real run). Inside you will find:

- `summary_mAP.csv`: the official mAP numbers.
- `val_per_class.csv` (and `test_per_class.csv` if you ran the test split): the per-behaviour table.
- A `raw` folder: the evaluation log, the raw result files, the saved scores, and the chart images.

### 5.4 How to read the numbers

- **mAP (macro, all 23):** the average AP over all 23 behaviours. By the dataset's protocol it includes the seven behaviours the model was never trained on, which pulls it down on purpose.
- **mAP excluding the extreme tail:** the fairer headline number.
- **No-tail mAP:** the average over just the 16 trained behaviours.
- **Weighted mAP:** AP weighted by how common each behaviour is, so common behaviours count more.
- **Supercommon, head, mid and tail mAP:** the average AP for groups of behaviours sorted by how common they are, which shows how performance falls as behaviours get rarer.
- **AP divided by prevalence:** 1.0 means no better than guessing, so the higher the better.
- **F1 and balanced accuracy at 0.5:** computed over the 16 trained behaviours using the 0.5 cut-off. They are computed on every sample, so they can differ a little from the official AP.

We use mAP rather than plain accuracy because most behaviours are absent in most samples, so a model that always says "not present" would look accurate.

### 5.5 The results from the full validation run (5,620 samples)

- mAP over all 23 behaviours: 0.350.
- mAP excluding the extreme tail: 0.426.
- mAP over the 16 trained behaviours: 0.478.
- Weighted mAP: 0.522.
- Supercommon, head, mid and tail mAP: 0.633, 0.530, 0.358 and 0.009.
- Macro F1 at 0.5: 0.311. Macro balanced accuracy at 0.5: 0.653.

What this means:

- **Strongest behaviours:** embracing (AP 0.98, but only 70 samples), moving (0.73) and resting (0.70). Eating (0.58), solitary object playing (0.56), touching (0.55) and playing (0.54) are moderate.
- **Weakest behaviours:** manipulating object (0.09), grooming and being groomed (about 0.28), nursing and carrying.
- **Every trained behaviour beats guessing**, from about 2 times to 79 times its prevalence.
- **F1 is zero at the 0.5 cut-off** for manipulating object, carrying, being carried and nursing. The model ranks them better than chance but rarely gives them a probability above 0.5. Choosing a separate cut-off for each behaviour would help.
- **Small groups are noisy:** sleeping (28 samples), carrying (46), being carried (45), embracing (70) and being nursed (99).

If your slides quote slightly different numbers, for example 0.3518 for macro mAP, those come from a different run. Differences in the third decimal place are normal across different hardware and numeric precision. Quote everything from one run and say which run it is.

### 5.6 What this evaluation does not show

- No clip appears in two splits, but 6 of the 9 recording sessions in validation also appear in training, as different slices of the same sessions. The scores describe new clips from the same setting, not a new zoo.
- Every clip is centred on the same focal chimp in one enclosure.
- The head was trained for one epoch only.
- Pacing is not one of ChimpACT's 23 behaviours, so this test says nothing about pacing.

## 6. The prediction notebook (`chimp_predict_colab.ipynb`)

### 6.1 What it does

It runs the same frozen backbone and trained head on your clips. Because the head looks at one chimp at a time, the notebook first has to find each chimp. On top of the basic predictions it adds the ethogram, a pacing check, an object check and an optional pose drawing.

### 6.2 How to run it

Run the cells from the top. This is what each section does:

1. **Settings.** `SHARED_FOLDER` and `RESULTS_DIR` (which is the `predictions` folder inside the shared folder). `CHIMPACT_CLIPS` lists the names of ChimpACT clips to pull from the shared folder. `UPLOAD_OWN` decides whether you are asked to upload your own clips. `DETECTOR` is `"owlvit"` (find chimps automatically) or `"none"` (treat the whole frame, or the area in `BOX`, as one chimp, which suits a close-up of a single chimp). `DET_THRESH` is the detector's confidence cut-off.
2. **GPU, Drive and project code.** Same checks as in the evaluation notebook, plus the project zip upload and package installation.
3. **The prediction script.** Writes the file `predict_demo.py` into the project folder. You upload nothing here.
4. **Model files.** Downloads the backbone, finds or asks for the head checkpoint, and checks it (5,580 steps).
5. **Your clips.** Copies the clips named in `CHIMPACT_CLIPS` from the shared folder to the Colab disk, and optionally asks for uploads. Press Cancel upload if you have none. Re-run this section whenever you change `CHIMPACT_CLIPS`.
6. **Run.** Runs the prediction script on every clip (Section 6.3).
7. **Results.** Shows the prediction table, an activity-budget chart and the annotated video playing in the notebook.
8. **Ethogram, pacing and objects for every clip.** Two cells: the first loads the models once and defines the analysis, the second analyses every clip (Section 6.4).
9. **Summary across clips.** One table and chart for all clips, plus `show_video(name)` for a detailed look at any single clip.
10. **Pose (optional).** Pick one analysed clip, then draw pose on six frames.

Be aware that the files made in section 6 (the basic predictions) are stored on the Colab machine and disappear when the session ends. Sections 8 and 9 save their own results to the shared folder. If you also want to keep the section 6 files, run this after section 7:

```python
for f in glob.glob("/content/predictions/*"): shutil.copy(f, RESULTS_DIR)
```

### 6.3 What the basic prediction (section 6) does

1. It cuts each video into windows of about 2.5 seconds that do not overlap.
2. In each window it finds the chimps. OWL-ViT looks for "a photo of a chimpanzee", keeps detections above `DET_THRESH`, removes duplicates, and keeps up to six chimps.
3. It links boxes from window to window with a simple overlap-based tracker, giving each chimp a track number (approximate, as explained in Section 2).
4. It crops each chimp exactly as in Section 3, runs the backbone and the head, and keeps the 16 trained behaviours.
5. It writes, for each clip, a table with one row per chimp per window (the top three behaviours with their probabilities and the ethogram category), a summary file with the activity budget, and an annotated video with boxes and labels. For a still image it repeats the picture 16 times to make a clip, which gives weaker predictions because there is no motion.

### 6.4 What the batch analysis (sections 8 and 9) adds

It analyses each clip with a window every half second, and it tracks chimps with a centre-distance tracker that survives a few missed windows.

**Ethogram.** The 16 behaviours are grouped into your categories, and a category's score is the strongest behaviour inside it. Each window's category scores are scaled to add up to 100 percent. The mapping is:

- Locomotion: moving, climbing.
- Resting: resting, sleeping.
- Feeding: eating.
- Object manipulation: solitary object playing, manipulating object.
- Social: grooming, being groomed, embracing, carrying, being carried, nursing, being nursed, playing, touching.
- Stereotypic pacing: not in ChimpACT, so it comes from the separate rule below.

The activity budget per chimp is shown two ways: the averaged category scores ("how strongly the model sees each category") and the winning category in each window.

**Pacing rule (an unvalidated prototype, not a trained model).** Over sliding 20-second periods (moving on 5 seconds at a time), the rule flags a period as pacing-like when all of these hold: the chimp walked at least 3 body lengths in total; the net distance from start to finish is at most 40 percent of the distance walked; there are at least 3 direction reversals along one line; the sideways spread is at most half the length of that line; the line is at least 1 body length long; and the model also sees locomotion (average share of at least 0.25). The thresholds are guesses and are written at the top of the cell so you can change them. It shows how a pacing measure could be built. Do not present it as a measurement of pacing or zoochosis.

**Objects near chimps (Grounding DINO, an experimental prototype).**

- Each object name in `OBJECT_PROMPTS` is searched for separately. Asking for several names at once makes the model merge them into false labels such as "net puzzle feeder".
- It searches the area around each chimp (the chimp's box enlarged by 100 percent), once per second, because thin or small objects such as ropes are hard to find in a whole frame.
- An object counts as **near** a chimp if at least 30 percent of it lies inside the chimp's box (with a 15 percent margin) or its centre is within 0.6 chimp-lengths. It counts as **interacting** only if it is near and the behaviour model also scores object manipulation or feeding at 0.20 or more.
- Boxes that are too large (more than 40 percent of the frame) or that are really a chimp are dropped, and the notebook prints how many boxes were dropped and why.
- Edit `OBJECT_PROMPTS` to the objects that are really visible in your clips. The default is rope and rope net. A name for something that is not there can still produce false boxes.
- "Near" is not "using". The detector cannot tell a chimp pulling a rope from a chimp sitting next to it, and ropes, nets and logs are fixed structures rather than portable enrichment.

**Pose (section 10, optional and untested).** A pretrained animal pose model draws a skeleton on six frames. It was not trained on chimpanzees, so judge the drawings by eye. If they look wrong, say so and treat pose as future work (ChimpACT has its own pose labels you could train on).

### 6.5 What it saves

Results go into the `ethogram` folder inside `RESULTS_DIR`:

- `ethogram_summary_all_videos.csv`: one row per clip.
- `ethogram_budget_all_videos.png`: a stacked bar chart comparing clips.
- One sub-folder per clip, containing:
  - `ethogram_detections.csv`: one row per chimp per half-second window, with all 16 scores and the category shares.
  - `budget_soft.csv` and `budget_top_label.csv`: the two versions of the activity budget per chimp.
  - `pacing_windows.csv`: the pacing rule's result for each 20-second period.
  - `object_detections.csv`, `chimp_windows_with_objects.csv` and `object_interaction_summary.csv`: the objects found, which were near which chimp, and the seconds each chimp spent near or interacting with each object.
  - `pose_frames.png`, if you ran section 10.

### 6.6 Choosing clips

- To test on clips the model never trained on, use validation or test clips. The recording date is part of each file name, so pick clips from different dates for variety.
- Your own clips show how the model copes with new footage. Clips of 10 to 40 seconds work best. Because the head only saw one zoo, expect weaker results on very different footage, which is itself worth showing.
- Do not use footage from work (for example at Mandai) without permission.

### 6.7 What the prediction notebook does not show

- It is a demonstration. The measured performance is in the evaluation notebook.
- With this head, rare behaviours seldom reach 0.5 probability, so the top label is usually a common behaviour such as resting, touching, solitary object playing or moving.
- Activity budgets are model output with the same caveats as the evaluation. Moving and resting are the most reliable.
- Pacing and object interaction are unvalidated prototypes, and pose has not been shown to work on chimpanzees.
- Detection and tracking are not tuned. Track numbers split when chimps leave and come back.
- The batch cells (sections 8 and 9) were tested with stand-in models only, so check them on your first real run.

## 7. Which notebook to run, and when

- **To get numbers you can quote:** run the evaluation notebook, first with `EVAL_EVERY_NTH = 5` and then with 1.
- **To show the model on a clip:** run the prediction notebook, sections 1 to 7.
- **To compare several clips, or to see ethogram budgets and objects:** run sections 8 and 9 of the prediction notebook.
- **For a second confirmation of the evaluation numbers:** run the evaluation notebook with `EVAL_SPLITS = ["test"]`.

Rough times (estimates): setting up a new session takes 5 to 10 minutes, mostly the backbone download. Evaluation takes about 20 to 30 minutes per split. A 40-second clip in section 8 takes a few minutes with objects switched on, and much less with `USE_OBJECTS = False`.

## 8. Troubleshooting

- **"mount failed" when connecting Drive.** The permission pop-up was closed, blocked, or approved with the wrong Google account. Re-run, allow pop-ups, use one Google account, or choose "Disconnect and delete runtime" and start again.
- **"Shared folder not visible".** Add the shortcut (Organize, Add shortcut, My Drive), then run `drive.mount("/content/drive", force_remount=True)` and re-run the cell. If the shortcut has a different name, change `SHARED_FOLDER`.
- **"Cannot write into the shared folder".** You only have view access. Ask for Editor access.
- **FileNotFoundError for the head checkpoint.** This happens in a new session if the model-files cell was skipped. Run the whole model-files cell and upload the checkpoint when it asks.
- **SameFileError.** Fixed in the current model-files cell, which skips copying a file onto itself.
- **"No GPU".** Choose Runtime, Change runtime type, T4 GPU.
- **The zip is too big to upload.** You tried your whole project folder. Use the small code-only zip.
- **The optimiser steps are not 5,580.** The checkpoint is a debug or partial one. Use the full-data head.
- **The detector finds no chimps, or too many.** Lower or raise `DET_THRESH`, or use `DETECTOR = "none"` for a close-up of one chimp.
- **No objects kept.** Read the printed counts of boxes returned and dropped. If no boxes were returned, lower `BOX_THR`. If the names do not match, adjust `OBJECT_PROMPTS`.
- **False object names, such as "puzzle feeder".** These come from asking for objects that are not there, or from the older cell that asked for several names at once. Use only visible objects and the one-name-at-a-time version.
- **Colab disconnected during a run.** Re-run from the top. Results already saved to the shared folder are not lost.

## 9. References and related files

- ChimpACT: Ma, X., Kaufhold, S. P., Su, J., Zhu, W., Terwilliger, J., Meza, A., Zhu, Y., Rossano, F., & Wang, Y. (2023). https://arxiv.org/abs/2310.16447
- PriVi: Mueller, F. B., et al. (2026). https://arxiv.org/abs/2511.09675
- V-JEPA: Bardes, A., et al. (2024). https://arxiv.org/abs/2404.08471
- `predict_demo.py` is the script that section 3 of the prediction notebook writes; it can also be used on its own.
- `chimp_identity_colab.ipynb` is a separate, optional notebook that tries to name individual chimpanzees. It can only choose among the 23 chimps at Leipzig Zoo.
