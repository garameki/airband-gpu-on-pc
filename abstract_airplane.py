import glob
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
import wave
import numpy as np

# --- 設定項目 ---
STREAM_URL = "http://10.255.255.1:8001/radio.mp3"
ADSB_URL = "http://10.255.255.1:8000/get-aircraft"
APP_TOKEN = "your-secret-app-token"  # ← 実際のトークンに書き換えてください

WHISPER_EXE = r"C:\dev\airband_gpu\bin\whisper-cli.exe"
MODEL_DIR = r"C:\dev\airband_gpu\models"

SAMPLE_RATE = 16000
CHUNK_DURATION = 0.1
SILENCE_THRESHOLD = 0.003  # プラハ空耳を防ぐためノイズしきい値を最適化
SILENCE_LIMIT_SEC = 0.7
MAX_SPEECH_SEC = 10.0
MIN_SPEECH_SEC = 0.8

CALLSIGN_MAP = {
    "ALL NIPPON": "ANA", "ALPHA": "ANA",
    "JAPAN AIR": "JAL", "JULIET": "JAL",
    "SKYMARK": "SKY", "SHAMROCK": "SKY","STANDMARK": "SKY",  # ← "SKYMARK" が "SHAMROCK" に化けるのを補正！
    "PEACH": "APJ",
    "JETSTAR": "JJP", "JET": "JJP",
    "FEDEX": "FDX",
    "UPS": "UPS",
    "KOREAN AIR": "KAL", "KOREAN": "KAL",
    "ASIANA": "AAR",
    "DELTA": "DAL",
    "UNITED": "UAL", "UNIFORM": "UAL",    # ← "UNITED" が "UNIFORM" に化けるのを補正！
    "AMERICAN": "AAL",
    "CATHAY": "CPA",
    "SINGAPORE": "SIA",
    "EVA": "EVA", "DYNASTY": "CAL",       # ← チャイナエアラインのコールサインは "DYNASTY"！
    "CHINA SOUTHERN": "CSN", "CHINA EASTERN": "CES", "AIR CHINA": "CCA", "CHINA": "CCA",
    "STARFLYER": "SFJ", "AIR DO": "ADO", "SOLASEED": "SNJ"
}
ICAO_TO_SPOKEN = {v: k.title() for k, v in CALLSIGN_MAP.items()}

WORD_TO_DIGIT = {
    "ZERO": "0", "OH": "0", "ONE": "1", "TWO": "2", "THREE": "3", "TREE": "3",
    "FOUR": "4", "FOWER": "4", "FIVE": "5", "FIFE": "5", "SIX": "6",
    "SEVEN": "7", "EIGHT": "8", "NINE": "9", "NINER": "9"
}

def find_ggml_model() -> str:
    bins = glob.glob(os.path.join(MODEL_DIR, "*.bin"))
    if not bins:
        raise FileNotFoundError(f"{MODEL_DIR} に .bin モデルファイルが見つかりません。")
    return bins[0]

def words_to_numbers(text: str) -> str:
    words = re.findall(r'[A-Z0-9]+|[^\w\s]', text.upper())
    converted = [WORD_TO_DIGIT.get(w, w) for w in words]
    joined = " ".join(converted)
    return re.sub(r'(?<=\b\d)\s+(?=\d\b)', '', joined)

def extract_atc_info(text: str) -> dict:
    cleaned = words_to_numbers(text)
    cleaned = re.sub(r'(?<=\d)[\s,\-]+(?=\d)', '', cleaned)
    result = {"callsign": None, "candidate_numbers": [], "altitude_ft": None, "raw_text": text}

    # 1. 会社名＋数字の直接抽出
    airlines_pattern = "|".join(re.escape(k) for k in CALLSIGN_MAP.keys())
    cs_match = re.search(rf'\b({airlines_pattern})[\s,]+([0-9]{{1,4}}[A-Z]?)\b', cleaned)
    if cs_match:
        result["callsign"] = f"{CALLSIGN_MAP[cs_match.group(1)]}{cs_match.group(2)}"

    # 2. 高度の抽出（FLIGHT LEVEL / LEVEL）
    fl_match = re.search(r'\bLEVEL[\s,]+([1-4]\d{2})\b', cleaned)
    if fl_match:
        result["altitude_ft"] = int(fl_match.group(1)) * 100
    else:
        ft_match = re.search(r'\b(\d{4,5})[\s,]*(?:FEET|FT)\b', cleaned)
        if ft_match:
            result["altitude_ft"] = int(ft_match.group(1))

    # 3. 数字逆引き用の候補数字リスト（1〜4桁の数字をすべて拾う）
    nums = re.findall(r'\b(\d{1,4})\b', cleaned)
    result["candidate_numbers"] = nums

    return result


def get_live_adsb_aircraft() -> dict:
    aircraft_dict = {}
    try:
        req = urllib.request.Request(ADSB_URL, headers={"X-App-Token": APP_TOKEN})
        with urllib.request.urlopen(req, timeout=1.5) as res:
            data = json.loads(res.read().decode("utf-8"))

        ac_list = data.get("aircraft", data.get("data", {}).get("aircraft", [])) if isinstance(data, dict) else data
        for ac in ac_list:
            flight = str(ac.get("flight", "")).strip().upper()
            if flight:
                aircraft_dict[flight] = {
                    "alt": ac.get("alt_baro") or ac.get("altitude"),
                    "lat": ac.get("lat"),
                    "lon": ac.get("lon"),
                    "hex": ac.get("hex")
                }
    except Exception:
        pass
    return aircraft_dict

def build_dynamic_prompt(live_aircraft: dict) -> str:
    spoken_callsigns = []
    for flight in list(live_aircraft.keys())[:25]:
        match = re.match(r'^([A-Z]{3})(\d+[A-Z]?)$', flight)
        if match:
            icao, num = match.groups()
            spoken_callsigns.append(f"{ICAO_TO_SPOKEN.get(icao, icao)} {num}")
        else:
            spoken_callsigns.append(flight)
    active_str = ", ".join(spoken_callsigns) if spoken_callsigns else "All Nippon, Japan Air, FedEx, UPS"
    return (
        f"Tokyo Control, Hokukanto sector, 124.1. Active aircraft: {active_str}. "
        f"Flight level, descend, climb, maintain, cleared direct Sekiyado, MACKO, Daigo, Yuki."
    )

audio_queue = queue.Queue(maxsize=10)
stop_event = threading.Event()

def audio_reader_worker():
    ffmpeg_cmd = [
        "ffmpeg", "-i", STREAM_URL,
        "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE),
        "-ac", "1", "-loglevel", "warning", "-"
    ]
    process = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE)
    bytes_per_step = int(SAMPLE_RATE * 2 * CHUNK_DURATION)

    speech_buffer = []
    silence_chunks = 0
    is_speaking = False

    max_silence_chunks = int(SILENCE_LIMIT_SEC / CHUNK_DURATION)
    max_speech_chunks = int(MAX_SPEECH_SEC / CHUNK_DURATION)
    min_speech_chunks = int(MIN_SPEECH_SEC / CHUNK_DURATION)

    try:
        while not stop_event.is_set():
            raw_audio = process.stdout.read(bytes_per_step)
            if not raw_audio:
                print("\n[受信係] ストリームが切断されました。")
                break

            audio_chunk = np.frombuffer(raw_audio, dtype=np.int16)
            rms = np.sqrt(np.mean((audio_chunk.astype(np.float32) / 32768.0) ** 2))

            if rms > SILENCE_THRESHOLD:
                is_speaking = True
                speech_buffer.append(raw_audio)
                silence_chunks = 0
            else:
                if is_speaking:
                    speech_buffer.append(raw_audio)
                    silence_chunks += 1
                    if silence_chunks >= max_silence_chunks or len(speech_buffer) >= max_speech_chunks:
                        if len(speech_buffer) >= min_speech_chunks:
                            full_pcm = b"".join(speech_buffer)
                            if audio_queue.full():
                                try:
                                    audio_queue.get_nowait()
                                except queue.Empty:
                                    pass
                            audio_queue.put(full_pcm)
                        speech_buffer = []
                        silence_chunks = 0
                        is_speaking = False
    finally:
        process.kill()

def transcriber_worker(model_path: str):
    # 一時WAVファイルを使い回してディスクI/Oを最小化
    tmp_wav = os.path.join(tempfile.gettempdir(), "atc_vulkan_chunk.wav")

    while not stop_event.is_set():
        try:
            full_pcm = audio_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        with wave.open(tmp_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(full_pcm)

        live_aircraft = get_live_adsb_aircraft()
        dynamic_prompt = build_dynamic_prompt(live_aircraft)

        # Radeon RX 6600M (Vulkan) で推論実行
        cmd = [
            WHISPER_EXE,
            "-m", model_path,
            "-f", tmp_wav,
            "-l", "en",
            "--prompt", dynamic_prompt,
            "--suppress-regex", "PRAHA|RUZYNE|SHAMROCK|SPEEDBIRD|CSA|RYANAIR|FINNAIR",  # ← この2要素を追加！
            "-nt",  # タイムスタンプ不要（純粋なテキストのみ出力）
            "-np"   # ログ出力を抑制して高速化
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        text = res.stdout.strip()

        if text:
            info = extract_atc_info(text)
            print(f"[GPU-RAW] {text}")
            cs = info["callsign"]
            alt = info["altitude_ft"]

            matched_flight = None
            # パターンA: 抽出したコールサインがそのままADS-Bにいる
            if cs and cs in live_aircraft:
                matched_flight = cs
            # パターンB: 音声内の数字（例: "377", "63", "531"）が、今飛んでいるADS-B機の便名末尾と一致する
            elif not matched_flight:
                for num in info["candidate_numbers"]:
                    # 高度の数字と混同しないように除外
                    if alt and int(num) == alt // 100:
                        continue
                    matches = [f for f in live_aircraft.keys() if re.search(rf'^[A-Z]{{3}}0*{re.escape(num)}[A-Z]?$', f)]
                    # 該当する数字の飛行機が上空に1機だけなら確定！
                    if len(matches) == 1:
                        matched_flight = matches[0]
                        break

            if cs or alt or matched_flight:
                print(f"  👉 抽出: 推定便名={matched_flight or cs} / 音声高度={alt}ft")
                if matched_flight:
                    ac = live_aircraft[matched_flight]
                    print(f"  🎯 【ADS-B一致！】{matched_flight} | 実機高度: {ac['alt']}ft | 座標: ({ac['lat']}, {ac['lon']}) | HEX: {ac['hex']}")

if __name__ == "__main__":
    model_path = find_ggml_model()
    print(f"Radeon RX 6600M (Vulkan) エンジン準備完了: {os.path.basename(model_path)}")

    reader_thread = threading.Thread(target=audio_reader_worker, daemon=True)
    worker_thread = threading.Thread(target=transcriber_worker, args=(model_path,), daemon=True)

    reader_thread.start()
    worker_thread.start()

    print("Vulkan GPU 推論 ＋ ADS-B動的連携モードで稼働開始（Ctrl+Cで即終了）...")
    try:
        while reader_thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n終了シグナルを受信しました。停止します...")
    finally:
        stop_event.set()
        print("完全に停止しました。")
