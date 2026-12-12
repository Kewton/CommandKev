# Google Colab での学習 / Training on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kewton/CommandKev/blob/main/notebooks/colab_quickstart.ipynb)

## 日本語

Google Colab の NVIDIA GPU（T4 / L4 / A100）で CommandKev のアダプターとヘッドを学習し、較正済みの重みを手元へ持ち帰る手順は、[Google Colab で学習する](colab_training.ja.md) にまとめています。学習データの置き方、`repo_stratified_task_split/` の指定、`serve_config.yaml` の作成、持ち帰った重みの使い方、トラブル時の確認項目を扱います。

1 クリックで試すだけなら [`notebooks/colab_quickstart.ipynb`](../notebooks/colab_quickstart.ipynb) を開いてください。Part 1（公式プリセットの体感）→ Part 2（学習・較正・評価）→ Part 3（重みの確認とダウンロード）をフォームだけで完走します。

Mac（Apple Silicon、MLX）と NVIDIA GPU で手元で学習する手順は [モデルを学習する](training.ja.md) を参照してください。

## English

The Google Colab guide trains the CommandKev adapter and heads on an NVIDIA GPU runtime (T4 / L4 / A100) and carries the calibrated weights back to your machine: [Train on Google Colab](colab_training.en.md). It covers where to put the data, passing `repo_stratified_task_split/`, creating `serve_config.yaml`, using the downloaded weights, and troubleshooting.

To try it in one click, open [`notebooks/colab_quickstart.ipynb`](../notebooks/colab_quickstart.ipynb). Its forms run Part 1 (try the official preset) → Part 2 (train, calibrate, eval) → Part 3 (verify and download the weights) end to end.

For training locally on Mac (Apple Silicon, MLX) or an NVIDIA GPU, see [Train a model](training.en.md).
