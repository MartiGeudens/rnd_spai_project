# Initial analysis of the Train & Dev data

The numbers come from `outputs/dataset_analysis/summary/summary_report.md`, which is
produced by the scripts in this folder (see the end of this document). 

---

## Key observations

- **The data is complete and uniform.** Every session has all its expected files, and every
  audio file is a 48 kHz, single-channel, 16-bit WAV file.
- **People talk a lot, and often at the same time.** Someone is speaking during about 84 % of
  each recording, and about 26 % of the speaking time has two or more people talking together.
- **Speaker changes are frequent and speaking turns are short.** The median piece of speech
  by one person lasts 1.8 s, one piece in five is shorter than 1 s, and the speaker changes
  about 20 times per minute in the training sessions.
- **The moving microphone (R1) records about 9 dB quieter than the fixed microphone (D1)**,
  for both speech and background noise. Its signal-to-noise ratio is therefore about the same
  as D1's.
- **Background noise is moderate.** Speech is typically about 9–11 dB louder than the
  background. Low-frequency rumble, high-frequency hiss and mains hum are small.
- **R1 contains narrow, very stable tones at 4, 6 and 8 kHz** in 58 of 63 recordings, present
  about half of the time. D1 shows weaker tones at the same frequencies in about 15 recordings.
- **Over time, R1 behaves much like D1:** its background level and each speaker's loudness
  vary about as much as in D1. The clear difference is about **three times as many
  low-frequency bursts** (footsteps, handling) in R1.
- **A few sessions are annotated differently** from the rest, with very long or uniformly cut
  speech pieces.

---

## Terms and abbreviations

| Term | Meaning |
|---|---|
| **D1** | Fixed far-field microphone in the room. The input of the challenge's "fixed" track. |
| **R1** | Microphone carried by a person walking around the room. The input of the "moving" track. |
| **H1, H2, H3** | Fixed microphones on the table (H2 and H3 exist only in some sessions). |
| **Headset** | Close-talking microphone worn by one participant (one per person). |
| **D2** | Video camera. |
| **TextGrid** | Annotation file format of the Praat speech tool. It holds, per person, when they speak. |
| **Session** | One recorded conversation, named by date and number (e.g. `20260911-1`). |
| **Train / dev** | The official split: 56 training sessions (for building and tuning) and 7 development sessions (for checking). |
| **Segment** | One stretch of continuous speech by one person. |
| **Overlap** | Time when two or more people speak at the same moment. |
| **Pause** | Time when, according to the annotation, nobody speaks. Background noise is measured there. |
| **dB** | Decibel, a logarithmic unit for level ratios. +6 dB ≈ twice the amplitude; +20 dB = 10 times. |
| **dBFS** | Decibels relative to full scale. 0 dBFS is the loudest value a recording can store, so all levels are negative. |
| **RMS** | Root mean square: the average signal level over a stretch. |
| **SNR** | Signal-to-noise ratio: how much louder speech is than the background, in dB. |
| **Hz, kHz** | Hertz (cycles per second) and kilohertz (1,000 Hz), for frequency. |
| **Median, p10, p90** | The median is the middle value. 10 % of values lie below p10, and 90 % below p90. |
| **Clipping** | When the sound is louder than the recording can store, so the waveform's peaks are cut flat. |

---

## 1. The recordings

| Device | Files | Typical average level (RMS, median) | Typical loudest moment (peak, median) |
|---|---|---|---|
| D1 | 63 of 63 | −41 dBFS | −8 dBFS |
| R1 | 63 of 63 | −50 dBFS | −15 dBFS |
| H1 / H2 / H3 | 63 / 40 / 19 | −39 / −39 / −35 dBFS | −4 / −2 / 0 dBFS |
| Headsets | 316 of 316 | −34 dBFS | 0 dBFS |
| Video (D2) | 63 of 63 | - | 32 GB in total |

- **Format:** every audio file has a 48 kHz sample rate and one channel.
- **Totals:** 27.0 h of D1 audio and 26.8 h of R1 audio.
- **R1 is quieter than D1:** about 8.6 dB lower on average per session (anywhere between
  14.6 dB lower and 15.2 dB higher). The loudest R1 moments still stay about 15 dB below the
  maximum.
- **Clipping occurs only in the headsets.** They are close to the mouth, so loud moments reach
  the maximum: 29 of 316 headset files have more than 0.01 % clipped samples, at most 0.83 %.
  D1 and R1 have practically no clipping.
- **The quietest recordings** are both from session 20260929-2: D1 at −72 dBFS and R1 at
  −65 dBFS on average. Several other R1 recordings sit around −60 dBFS.
- **R1 and D1 have different lengths** within a session. R1 is typically 3 s shorter, but the
  difference ranges from 309 s shorter to 93 s longer; in 31 of 63 sessions they differ by more
  than 5 s.
- **Annotation longer than the audio:** in three sessions the annotation file covers more time
  than the audio file:
  - 20260911-1, headsets: 0.07 s;
  - 20260911-6, headsets: 7.4 s;
  - 20260911-5, all recordings: 21.7 s.

## 2. The annotations (who speaks when)

The numbers below come from the D1 annotation. The R1 annotation gives practically the same
totals (22.65 h vs 22.75 h of speech).

- **Speakers:** 40 people in total, 2 to 8 per session. Four is the most common (26
  sessions).
  - 28 people appear in the training sessions and 20 in the development sessions.
  - 8 people (P037-P044) appear in both.
- **Amount of speech:** someone is talking during about 84 % of each recording, which leaves
  little silence.
- **Overlap:** 25.8 % of all speaking time has two or more people talking at once. It varies
  strongly between sessions, from 0 % (20260923-5) to 82 % (20260916-4).
- **Speech pieces:** about 43,000 in total. Half are shorter than 1.8 s, one in five is
  shorter than 1 s, and one in ten is longer than 5 s.

| | Train (56 sessions) | Dev (7 sessions) |
|---|---|---|
| Speakers per session | 2–8 (average 5) | 4–8 (average 5) |
| Share of time with speech | 84 % | 85 % |
| Overlap, share of speaking time | 26.9 % | 16.7 % |
| Typical (median) speech piece | 2.0 s | 2.2 s |
| Speaker changes per minute | 20 | 14 |

The development sessions are calmer than the training sessions: less overlap and fewer speaker
changes.

**Sessions annotated in a different style:**
- **20260916-4 and 20260916-6:** about two thirds of the speaking time (65 % and 62 %) is in
  pieces longer than 20 s. The longest pieces are about 110 s and 100 s, which is much longer
  than a normal speaking turn.
- **20260910-6 and 20260918-2:** most pieces (72 % and 66 %) are 4–8 s long, and almost none is
  shorter than 1 s. This looks like speech cut into regular chunks rather than at natural turn
  boundaries.

## 3. Background noise and signal quality

Background noise is measured in the pauses between annotated speech (with a 0.25 s margin
around speech). Speech is everywhere, so pauses are scarce: typically about 1.5 minutes of
usable pause per recording, and only about 15 s in one recording out of ten.

| Measure (median over recordings) | D1 | R1 |
|---|---|---|
| Background level in the pauses | −56 dBFS | −65 dBFS |
| Speech level | −41 dBFS | −49 dBFS |
| SNR per stretch of speech | 9.3 dB | 10.5 dB |
| Share of speech time with SNR below 10 dB | 41 % | 37 % |
| Short loud events in the pauses (per minute of pause) | 21 | 28 |

- **SNR spread:** in the middle 80 % of recordings, the median SNR lies between about 1 and
  15 dB for D1, and between −3 and 16 dB for R1.
- **R1 vs D1:** R1's speech and background are both about 9 dB lower than D1's (−8.6 and
  −9.4 dB). The SNR is therefore about the same (median difference 0 dB). Per session, R1 has
  the better SNR by more than 3 dB in 17 sessions and the worse by more than 3 dB in 10.
- **Very low SNR:** in ten recordings the median SNR is about −5 dB or lower, three of them at
  −30 dB (the lowest value the measurement reports). In these the annotated pauses are as loud
  as, or louder than, the annotated speech. The list is in the summary report.
- **Rumble and hiss are small.** The low-frequency rumble (20–80 Hz) is about 25–27 dB below
  the main noise band (80 Hz–8 kHz), and the hiss above 8 kHz about 22–23 dB below it.
- **Mains hum at 50 Hz** shows up in 6 D1 recordings: 7–9 dB above its surroundings, and 15 dB
  in the very quiet 20260929-2. No R1 recording shows hum, and none shows 60 Hz.
- **Short loud events** (clicks, knocks, bumps) are common in the pauses, and R1 has about a
  third more of them than D1.
- **Narrow tones:** the noise spectrum averaged over the pauses shows narrow lines at 4, 6 and
  8 kHz in 19, 15 and 13 R1 recordings, and almost never in D1 (at most 1). Section 4 looks at
  these tones more closely.

## 4. How the moving microphone (R1) behaves over time

Each recording was followed over its whole length, with D1 of the same session as the
non-moving comparison.

**Tones at 4, 6 and 8 kHz.** These were measured every 5 s over the whole recording.

| | Recordings with a steady tone | Share of time present | Height above surroundings | Frequency variation within a recording |
|---|---|---|---|---|
| R1 | 58 of 63 | about 45 % | about 10.7 dB | 0.11–0.14 Hz |
| D1 | 14–15 of 63 | about 20 % | about 7.5 dB | — |

- **The tones sit at fixed frequencies:** 3999.95, 5999.96 and 7999.98 Hz, varying by only
  about a tenth of a hertz. That stability suggests an electronic origin rather than a sound
  from people or the room.
- **They come and go**, present about half of the time in R1. That is why averaging over the
  pauses (section 3) found them in fewer recordings.
- **D1 has the same frequencies in about 15 recordings, but weaker.**

**Variation over time (medians over the 63 sessions):**

| Measure | D1 | R1 | R1 − D1 |
|---|---|---|---|
| How much the background level moves (spread over the recording) | 7.4 dB | 8.4 dB | +0.4 dB |
| How much the background level changes within 10 s | 2.0 dB | 2.4 dB | +0.2 dB |
| How much one speaker's loudness varies across their solo speech | 8.6 dB | 9.3 dB | +0.1 dB |
| Loudness change between a speaker's consecutive solo pieces | 2.8 dB | 2.9 dB | −0.0 dB |
| Low-frequency bursts (20–80 Hz) per minute | 0.47 | 1.42 | about 3× |

- **The background level** moves about as much in R1 as in D1. R1's spread is more than 3 dB
  larger in only 4 of 63 sessions.
- **A speaker's loudness** varies about as much in R1 as in D1, even though the R1 microphone
  moves. In 7 of 63 sessions R1's variation is more than 3 dB larger than D1's. "Solo speech"
  means stretches of at least 1 s where only that person talks.
- **Low-frequency bursts** (footsteps, handling of the microphone, bumps) are about three times
  as frequent in R1, and more frequent than in D1 in 57 of 63 sessions. In R1 they happen
  slightly more often during speech (0.76 per minute) than in pauses (0.64 per minute).

## 5. Totals

| | Sessions | Audio | Speech |
|---|---|---|---|
| D1 | 63 (56 train, 7 dev) | 27.0 h | 22.7 h |
| R1 | 63 (56 train, 7 dev) | 26.8 h | 22.6 h |

---

## Where the numbers come from

The scripts in this folder produce the outputs used here. Run them from the repository root,
in this order:

| Script | What it produces |
|---|---|
| `reference.py` | Who-spoke-when files per session for D1 and R1, built from the annotations |
| `audio_overview.py` | A list of all recordings with format, length, level and clipping |
| `noise.py` | Background noise, SNR, hum, short events and spectra per recording |
| `r1_noise_dynamics.py` | Tones, background-level and loudness variation, and low-frequency bursts over time, R1 vs D1 |
| `analyse_outputs.py` | `outputs/dataset_analysis/summary/summary_report.md` and its tables, which this document is based on |

The required Python packages are listed in `requirements.txt` at the repository root.
