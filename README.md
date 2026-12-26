# Strata NemoChonk RDNA4 (`gfx1200`) Prefill & Decode Optimization

[Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.42` / `ncx 0.1.94`, commit `64056e7`) の **Mistral 5 NemoChonk-Nano-95B-A7B** 向け HIP バックエンドに対して、**RDNA4 (`gfx1200` / AMD Radeon RX 9060 XT 16 GB)** ネイティブの **BF16 / INT8 WMMA カーネル群**を追加・徹底最適化したパッチおよびビルド・テスト一式です。

- **16K Prefill (`IQ2_S`, `bench`)**: **`2,274.5 tok/s`**（7.20 秒、Stock 比 **約 2.8〜3.0×**）
- **48K Prefill (`IQ2_S`, `bench`)**: **`2,255.3 tok/s`**（49,152 tok を 21.79 秒、Stock ~65 秒から **約 3.0×**）
- **ライブ API 実測 (`IQ2_S`, 128K ctx + DMTP-5 + Vision CPU + 会話キャッシュ 8 GiB)**:
  - 17.5K Needle: Prefill **`1,760.3 tok/s`**（9.94 秒）/ Decode **`67.8 tok/s`**（完全一致 PASS）
  - 53.2K Needle: Prefill **`1,783.2 tok/s`**（29.85 秒）/ Decode **`59.6 tok/s`**（完全一致 PASS）
  - セッション切替復帰（17.6K）: 合計 **`0.668 秒`** / Decode **`84.3 tok/s`**（完全一致 PASS）
- **新規・最適化 43 カーネルすべて VGPR/SGPR スピル 0・スクラッチメモリ 0**

---

## 主な最適化内容 (`v0.1.94-gfx1200-opt2`)

### 1. GDP Chunk-16 WY スキャン（`kernels/ncx_hip_gdp_wmma.cuh`）
- `k_gdp_wy_prep_c16_gfx12<Full16>`: スレッド固有の `sW[48]` を VGPR 化（0 spill）＋ `sQ_save` 廃止で LDS を `42.9 → 31.5 KiB` に縮小（3 → 4 blocks/WGP）、4 並列アンロールで前進代入を高速化。
- `k_gdp_wy_scan_c16_gfx12`: `sU` を `ubuf` union 内へ統合して LDS を `23,552 → 21,760 B` に縮小し **16 WGP × 6 blocks = 全 96 ブロックを 1-Wave 完全同時常駐化**。さらに `sKt[136][56]` パディング＋`ds_store_b32` で 16-way バンク競合を解消。
- `launch_gdp_wy_gfx12`: 既定 `sub_chunks=4`（3.54 MiB < 4 MiB L2 オンチップ受け渡し、`NCX_WY_SUB` で上書き可）＋初回一発確保で OOM スラッシング防止。
- **効果**: `g_scan` **`0.450 → 0.054 ms/tok`（8.3× 高速化）**

### 2. DSA Indexer / MQA（`kernels/ncx_hip_dsa_wmma.cuh`）
- `k_mqa_prefill_tc_w4_gfx12`: `sm_vt[272][24]` パディング＋2 行ペア `ds_store_b32`＋レーン回転で **32-way バンク競合を解消**、空き VGPR 枠で `V` 先行プリフェッチ、`__builtin_amdgcn_exp2f` 化、先頭 `top` トークンの `-1` パディングタイルスキップ。
- `k_dsa_indexer_scores_gfx12`: 2D グリッド軸を `(t0, j0)` へ反転し 48K 時の 4 MiB L2 再利用を 16 倍化、`sW[64][9]` でバンク競合解消。
- `k_dsa_indexer_scores_smallt_gfx12`: Decode / DMTP-5（`1 <= T < 32`）向け 2-tok × 8-head M 軸パック GFX12 WMMA Indexer（LDS 0 B / 48 VGPR / HIP Graph 対応）。
- **効果**: `dsa_mqa` **`0.141 → 0.022 ms/tok`（6.4× 高速化）**、`dsa_idx` **`0.059 → 0.013 ms/tok`（4.5× 高速化）**

### 3. 全 6 GSQ-RCO コーデック対応 MoE Grouped Prefill（`kernels/ncx_hip_iq2s_wmma.cuh`）
- `GSQ-RCO` モデルに含まれる全 6 コーデック（`IQ2_S`, `IQ3_XXS`, `IQ2_XS`, `IQ2_XXS`, `IQ3_S`, `IQ1_M` — 全 28 MoE 層 / 56 テンソル 100% カバー、W1/W2 独立ディスパッチ）を RDNA4 特化：
  - 各コーデックの LUT（1〜8 KiB）を **LDS 常駐化**し、グローバル LUT ランダムギャザーを完全解消。
  - **Half-Warp 協調 3〜5 ロード**＋`permlanex16`/`v_perm_b32` で superblock あたりの VMEM 命令数を最大 1/24 に圧縮。
  - サブスケール `(2*sc4 + 1)` を 128 要素単位で **厳密 `int32` 累積**し、`xsc` ロードと FP32 変換を 1/4〜1/8 化。
  - **W1 エピローグへ `act_relu2 + (fwht128) + quant128` を完全融合**（`sc.h` 160 MiB 往復と `k_expert_act_q8_hip` 廃止）。
  - レイヤ先頭 1 回の **`zb` 事前 INT8 量子化**（`sc.h` 先頭再利用で追加 VRAM 0 B）＋ `KT=256` ステージング＋ **3-Bucket（`NT_M = 1, 2, 4`）**。
- **効果（純 GPU 計算）**: `x_w1` **`0.215 → 0.105 ms/tok`（2.05×）**、`x_w2` **`0.155 → 0.060 ms/tok`（2.58×）**

### 4. Zen 3 CPU エキスパート最適化（`build/build_ncx.py`）
- AVX2 CPU エキスパート TU へ `-mbmi -mbmi2 -mlzcnt -mtune=znver3` を追加。

---

## ベンチマーク推移（RX 9060 XT 16 GB・`IQ2_S` 31.71 GiB）

| 段階 | 4K Prefill | 16K Prefill | 48K (49,152) Prefill | 素の Decode (49K) |
|---|---:|---:|---:|---:|
| Stock `0.1.94` (`IQ2_XXS` 参考) | 598.8 tok/s | 835.2 tok/s | ~754 tok/s | 46.09 tok/s |
| `v0.1.94-gfx1200-opt` (v1, `IQ2_S`) | 882.1 tok/s | 1,316.0 tok/s | 1,275.3 tok/s | 44.64 tok/s |
| Phase 1 (GDP/DSA 徹底最適化, `NCX_PROF=1`) | 1,014.9 tok/s | 1,649.7 tok/s | 1,586.5 tok/s | 45.83 tok/s |
| **v2 (Phase 1+2 全盛り, 本番 `prefill_super`)** | **1,047.5 tok/s** | **2,274.5 tok/s** (7.20s) | **2,255.3 tok/s** (21.79s) | **48.98 tok/s** |

### ライブ API 実測（`IQ2_S`, 128K ctx + DMTP-5 ON + Vision CPU + `--conversation-cache-mib 8192`）

| テスト項目 | v1 (`IQ2_S`) | **v2 (`IQ2_S`)** | 精度検証 |
|---|---:|---:|---|
| 短文日本語 (`temp=1.0`, `medium`) | Dec 54.5 tok/s | **Dec 54.6 tok/s** | 自然な日本語・思考制御 OK |
| 17.5K Needle (`temp=0`) | PP 1,218.7 / Dec 66.5 | **PP 1,760.3 (9.94s) / Dec 67.8** | 完全一致 **PASS** |
| セッション切替 → 17.6K 復帰 | — | **合計 0.668s / Dec 84.3** | 完全一致 **PASS** |
| 53.2K Needle (`temp=0`) | PP 1,301.9 / Dec 71.5 | **PP 1,783.2 (29.85s) / Dec 59.6** | 完全一致 **PASS** |
| コード解説 400 tok (`temp=0`) | Dec 62.4 tok/s | **Dec 61.5 tok/s** | 品質良好 |

---

## パッチ適用・リビルド手順

```bash
# 1. 上流 Strata の対象コミットを取得
git clone --filter=blob:none --no-checkout https://github.com/Niko1221/Strata.git
cd Strata
git checkout 64056e7

# 2. 追加カーネル配置とパッチ適用
cp /path/to/kernels/ncx_hip_gdp_wmma.cuh engine/src/nemochonk/ncx/
cp /path/to/kernels/ncx_hip_dsa_wmma.cuh engine/src/nemochonk/ncx/
cp /path/to/kernels/ncx_hip_iq2s_wmma.cuh engine/src/nemochonk/ncx/
git apply /path/to/patches/strata-nemochonk-rdna4-wmma.patch

# 3. ビルド（build/build_ncx.py 内の ROCM / REPO パスを環境に合わせて調整）
python3 /path/to/build/build_ncx.py --force
```

---

## A/B テスト・フォールバック用環境変数

| 環境変数 | 動作 |
|---|---|
| `NCX_GDP_SCAN=2` | GDP Chunk-16 WY WMMA を無効化し、スカラー版 `k_gdp_scan_prompt` へフォールバック |
| `NCX_WY_SUB=4..64` | GDP WY ワークスペースのサブチャンク数を指定（既定 `4` = 3.54 MiB < 4 MiB L2） |
| `NCX_DSA_WMMA=0` | DSA Indexer (Prefill + Decode `smallt`) / MQA WMMA を無効化し、ポータブル版へフォールバック |
| `NCX_IQ2S_FAST=0` | 全 6 コーデック高速 MoE Grouped Prefill を無効化し、上流 `k_expert_iq_w1/w2_wmma_hip` へフォールバック |
| `NCX_PROF=1` | レイヤー・カーネル別プロファイル出力を有効化（※有効時は `prefill_super` がオフになります） |

## ライセンス

- 上流 [Niko1221/Strata](https://github.com/Niko1221/Strata) および本リポジトリの追加コード・パッチは **MIT License**（[LICENSE](./LICENSE)）です。
- GitHub Release に添付されたビルド済みバイナリに含まれるサードパーティコンポーネント（`zstd-dec` / `stb_image`）のライセンス条項は [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md) を参照してください。
