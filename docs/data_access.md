# Data access checklist

## TORGO

Official page https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html
(also distributed by the LDC as LDC2012S02).

- [x] Terms. Free for academic, non-profit use. Any publication must cite at least one of the
      TORGO papers listed on the official page. Commercial use and redistribution are not
      addressed, so audio and transcripts are never committed here.
- [x] Speakers. 8 dysarthric (F01, F03, F04, M01 to M05) with cerebral palsy or ALS, and 7 controls
      (FC01 to FC03, MC01 to MC04).
- [x] Official download. Four archives (F, FC, M, MC), 18 GB uncompressed in total.
- [x] Microphones. Head-mounted and array microphone, both downsampled to 16 kHz. The same
      utterance can exist for both microphones, so keep a single microphone per experiment.
- [x] Prompt types. Non-words, short words, restricted sentences, and unrestricted descriptions
      of photo cards. Only short words and restricted sentences have a reliable reference text.
- [ ] Severity per speaker. Not on the official page. Frenchay assessments may sit in the
      `Notes` folders of the corpus, otherwise use the labels of a cited paper.
- [ ] Utterance and duration counts per speaker, computed from our own manifest.

### Hugging Face mirror used for prototyping

`abnerh/TORGO-database` contains only short words and restricted sentences, 16,552 utterances,
about 5.5 h of dysarthric and 8 h of control speech, about 1.6 GB. Transcripts are normalized
and "xxx" items are removed. Speaker, session and microphone are encoded in the file name.
It is a third-party mirror, so results reported in the README must state which version was used.

## C2SI (optional extension)

- [ ] Access conditions and who to contact
- [ ] Licence, possible restrictions on publishing results
