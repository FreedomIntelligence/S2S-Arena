# <p align="center">S2S-Arena</p>

<p align="center">
  <img src="https://img.shields.io/badge/S2S--Arena-Paralinguistic%20Instruction%20Following-7C3AED?style=for-the-badge" alt="S2S-Arena logo">
</p>

<p align="center">
  <b>Evaluating Paralinguistic Instruction Following in Speech-to-Speech Models</b>
</p>

<p align="center">
  <a href="https://2026.aclweb.org/"><img src="https://img.shields.io/badge/ACL%202026-Main%20Conference-blue" alt="ACL 2026 Main Conference"></a>
  <a href="#dataset"><img src="https://img.shields.io/badge/Dataset-Coming%20Soon-orange" alt="Dataset status"></a>
  <a href="#evaluation"><img src="https://img.shields.io/badge/Evaluation-Coming%20Soon-orange" alt="Evaluation status"></a>
  <a href="#leaderboard"><img src="https://img.shields.io/badge/Leaderboard-Coming%20Soon-orange" alt="Leaderboard status"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> |
  <a href="#news">News</a> |
  <a href="#benchmark">Benchmark</a> |
  <a href="#dataset">Dataset</a> |
  <a href="#evaluation">Evaluation</a> |
  <a href="#leaderboard">Leaderboard</a> |
  <a href="#citation">Citation</a>
</p>

---

## Overview

**S2S-Arena** is the official repository for our ACL 2026 main conference paper:

> **S2S-Arena: Evaluating Paralinguistic Instruction Following in Speech-to-Speech Models**

Recent speech-to-speech (S2S) systems are becoming increasingly natural spoken agents, but existing benchmarks still rely heavily on text-based evaluation. They often miss key paralinguistic cues such as prosody, emotion, speaking style, and speaker traits, which are essential for expressive and human-like communication.

S2S-Arena is a speech-native benchmark for evaluating instruction-following S2S models. It explicitly assesses both semantic understanding and paralinguistic expression through a multi-level interaction protocol and an arena-style pairwise evaluation framework directly in the speech modality.

This repository is under active development. We are currently preparing the public release of the dataset, automatic evaluation scripts, and a continuously updated leaderboard.

## News
- **2026-06**: Released the Seed_data.
- **2026-05**: S2S-Arena was accepted to the ACL 2026 main conference.
- **Coming soon**: Automatic evaluation toolkit.
- **Coming soon**: Live leaderboard for S2S model comparison.


## Contact

For questions, feedback, or collaboration, please contact:

- Feng Jiang: [jiangfeng@suat-sz.edu.cn](mailto:jiangfeng@suat-sz.edu.cn)
- Benyou Wang: [wangbenyou@cuhk.edu.cn](mailto:wangbenyou@cuhk.edu.cn)

Issues and pull requests are also welcome.

## Citation

If you find S2S-Arena useful, please cite the [published ACL 2026 paper](https://aclanthology.org/2026.acl-long.1615/).

```bibtex
@inproceedings{jiang-etal-2026-s2s,
  title = {{S}2{S}-Arena: Evaluating Paralinguistic Instruction Following in Speech-to-Speech Models},
  author = {Jiang, Feng and Lin, Zhiyu and Liu, Yiyang and Xue, Liumeng and Bu, Fan and Du, Yuhao and Chen, Xiangying and Wang, Benyou and Li, Haizhou},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  booktitle = {Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  month = jul,
  year = {2026},
  address = {San Diego, California, United States},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2026.acl-long.1615/},
  doi = {10.18653/v1/2026.acl-long.1615},
  pages = {34962--34978},
  isbn = {979-8-89176-390-6}
}
```

## License

The license will be updated soon. Please contact the authors before using unreleased dataset or evaluation resources for commercial purposes.

## Acknowledgement

We thank the open-source speech and language model communities for their work. S2S-Arena builds on the progress of speech-to-speech modeling and aims to support more reliable, expressive, and human-aligned spoken interaction.