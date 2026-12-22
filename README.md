# airband-gpu-on-pc

Radeon GPU（Vulkan）と Whisper を使って、航空無線（エアバンド）の音声をリアルタイム文字起こしし、ADS-B データと連携する PC 用スクリプトです。

## 概要

サーバーから配信される航空無線の音声ストリーム（WebSocket / HTTP）を受信し、ローカル PC の GPU（Radeon RX 6600M / Vulkan）と ATC（航空管制）特化型 Whisper モデルを用いて高速に文字起こしを行います。認識結果から便名や高度を抽出し、稼働中の ADS-B データとリアルタイムに照合します。

## 動作環境

* **OS**: Windows 11
* **GPU**: AMD Radeon RX 6600M（Vulkan 対応ドライバ）
* **Python**: 3.x（仮想環境 `venv` を使用）

## ディレクトリ構成

大容量ファイルや環境依存ファイルは `.gitignore` で除外しています。別環境で再現する際は以下の構成になるように配置してください。

```text
airband_gpu/
├── abstract_airplane.py   # メイン実行スクリプト（WS / HTTP 切替対応）
├── bin/                   # 実行バイナリ類（whisper-cli.exe / ffmpeg 等 ※Git管理外）
├── models/                # Whisper モデルファイル（※Git管理外）
│   └── whisper-large-v3-finetuned-for-ATC-ggml.bin
├── venv/                  # Python 仮想環境（※Git管理外）
├── .gitignore
├── requirements.txt       # Python 依存ライブラリ一覧
└── README.md
```

## セットアップ手順

### 1. リポジトリのクローン
```powershell
git clone git@github.com:garameki/airband-gpu-on-pc.git
cd airband-gpu-on-pc
```

### 2. Python 仮想環境の作成とライブラリ導入
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
※手動で入れる場合は `pip install numpy scipy websockets` を実行します。

### 3. バイナリ・モデルの配置
* `bin/` フォルダに Vulkan 対応の `whisper-cli.exe`（および HTTP モード用の `ffmpeg`）を配置します。
* `models/` フォルダに `whisper-large-v3-finetuned-for-ATC-ggml.bin` を配置します。

### 4. 設定値の確認
`abstract_airplane.py` 先頭の接続先・トークンを環境に合わせて設定します。
* `WS_STREAM_URL`: `ws://10.255.255.1:8002`（48kHz PCM 受信・自動再接続対応）
* `HTTP_STREAM_URL`: `http://10.255.255.1:8001/radio.mp3`（ffmpeg 受信）
* `ADSB_URL`: `http://10.255.255`
* `APP_TOKEN`: ADS-B API 用の認証トークン

## 使い方

1. 仮想環境を有効化します。
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   ※PowerShell の実行ポリシーでブロックされる場合は、先に `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` を実行してください。

2. スクリプトを実行します（終了は `Ctrl + C`）。
   ```powershell
   # WebSocket モード（8002）で起動（デフォルト）
   python .\abstract_airplane.py

   # 従来の HTTP（ffmpeg / 8001）モードで起動
   python .\abstract_airplane.py --mode http
   ```

## 主な機能

* **受信モード切替（`--mode ws` / `http`）**: 低遅延な WebSocket 受信（切断時の自動再接続付き）と、従来の `ffmpeg` 経由 HTTP 受信をコマンド引数または設定フラグで切り替え可能。
* **動的プロンプト生成**: ADS-B から現在飛行中の機体リストを取得し、Whisper の `--prompt` に反映することでコールサインの認識精度を向上。
* **空耳補正＆数字逆引き照合**: 誤認識しやすい航空会社名（`AEROFLOT` → `ANA` など）の補正と、便名末尾の数字による ADS-B 機体データの自動マッチング。
