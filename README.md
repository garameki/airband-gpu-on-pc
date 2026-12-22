\# airband-gpu-on-pc



Radeon GPU（Vulkan）と Whisper を使って、航空無線（エアバンド）の音声をリアルタイム文字起こしし、ADS-B データと連携する PC 用スクリプトです。



\## 概要



サーバーから配信される航空無線の音声ストリームを受信し、ローカル PC の GPU（Radeon RX 6600M / Vulkan）と ATC（航空管制）特化型 Whisper モデルを用いて高速に文字起こしを行います。



\## 動作環境



\* \*\*OS\*\*: Windows 11

\* \*\*GPU\*\*: AMD Radeon RX 6600M（Vulkan 対応ドライバ）

\* \*\*Python\*\*: 3.x（仮想環境 `venv` を使用）



\## ディレクトリ構成



大容量ファイルや環境依存ファイルは `.gitignore` で除外しています。再現時は以下の構成になるように配置してください。



```text

airband\_gpu/

├── abstract\_airplane.py   # メイン実行スクリプト

├── bin/                   # 実行バイナリ類（whisper.cpp / ffmpeg 等 ※Git管理外）

├── models/                # Whisper モデルファイル（※Git管理外）

│   └── whisper-large-v3-finetuned-for-ATC-ggml.bin

├── venv/                  # Python 仮想環境（※Git管理外）

├── .gitignore

└── README.md

```



\## セットアップ手順



\### 1. リポジトリのクローン

```powershell

git clone git@github.com:garameki/airband-gpu-on-pc.git

cd airband-gpu-on-pc

```



\### 2. Python 仮想環境の作成とライブラリ導入

```powershell

python -m venv venv

.\\venv\\Scripts\\Activate.ps1

pip install numpy

\# ※その他、使用しているライブラリがあれば追加（websockets, requests など）

```



\### 3. バイナリ・モデルの配置

\* `bin/` フォルダに Vulkan 対応の推論バイナリや `ffmpeg` を配置します。

\* `models/` フォルダに `whisper-large-v3-finetuned-for-ATC-ggml.bin` を配置します。



\## 使い方



1\. 仮想環境を有効化します。

&#x20;  ```powershell

&#x20;  .\\venv\\Scripts\\Activate.ps1

&#x20;  ```

&#x20;  ※PowerShell の実行ポリシーでブロックされる場合は、先に `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` を実行してください。



2\. スクリプトを実行します（終了は `Ctrl + C`）。

&#x20;  ```powershell

&#x20;  python .\\abstract\_airplane.py

&#x20;  ```



\## 接続先メモ



\* \*\*HTTP ストリーム（ffmpeg 受信）\*\*: `http://10.255.255`

\* \*\*WebSocket ストリーム\*\*: `ws://10.255.255.1:8002`（※対応予定／切替用）



