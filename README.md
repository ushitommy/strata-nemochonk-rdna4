# Strata NemoChonk RDNA4 (`gfx1200`) Prefill & Decode Optimization

[Niko1221/Strata](https://github.com/Niko1221/Strata) (**`v0.2.44` / `ncx 0.1.96`**, commit `464a7bde8`) の **Mistral 5 NemoChonk-Nano-95B-A7B** 向け HIP バックエンドに対して、**RDNA4 (`gfx1200` / AMD Radeon RX 9060 XT 16 GB)** ネイティブの **BF16 / INT8 WMMA カーネル群**を統合・最適化したパッチおよびビルド・設定一式です。

公式 `v0.2.44` の Decode 改善（`T>0` ロスレス Sampled DMTP-5・並列 Wave32 Top-K・単一パス `HipActBuf`）と、本リポジトリの RDNA4 Prefill 最適化（GDP WY-c16 / DSA MQA & Indexer / 全 6 コーデック融合 MoE Grouped Prefill）＋ HIP サーバー運用チューニング（`NCX_SERVE_SUPER=1` ＋ 全量 pinned RAM）を組み合わせることで、**16 GB VRAM の RX 9060 XT 上で `GSQ-RCO IQ3_XXS`（Base 比 99.8% 精度）を実用爆速で常用可能**にしています。

- **48K Prefill (`IQ3_XXS` / `IQ2_S`, `bench`)**: **`2,267.7 tok/s`**（公式 `0.1.96` 比 **+55%**, Stock `0.1.94` 比 **約 3.0×**）
- **本番ライブ API 実測 (`IQ3_XXS`, 128K ctx + DMTP-5 + `NCX_SPEC_SAMPLED=1` + `NCX_SERVE_SUPER=1` + 全量 pinned 30.49 GiB)**:
  - **53.2K Needle**: Prefill **`2,252.2 tok/s`**（23.64 秒）/ Decode **`70.6 tok/s`**（完全一致 **PASS**）
  - **17.5K Needle**: Prefill **`1,867.3 tok/s`**（9.37 秒）/ Decode **`60.5〜69.2 tok/s`**（完全一致 **PASS**）
  - **53.3K 追撃ターン (`T=1.0`)**: Decode **`75.9〜94.3 tok/s`**
  - **実運用 114 リクエスト平均**（平均入力 **76,425 tok**・再利用 94%）: **Decode 平均 `77.0 t/s`（max `140.7 t/s`） / Prefill 平均 `1,771 t/s`（max `2,232 t/s`）**
- **カスタム RDNA4 カーネル 44 個すべて VGPR/SGPR スピル 0・スクラッチメモリ 0**

---

## 主な最適化内容 (`v0.1.96-gfx1200-opt`)

### 0. 上流 Strata `v0.2.44` (`ncx 0.1.96`) ベースの Decode 改善を継承
- **`NCX_SPEC_SAMPLED=1`**: `T=1.0`（サンプリング時）でもロスレスで DMTP-5 投機デコードを有効化（※公式は 22 GiB 以上のみ既定 ON のため、16 GB RDNA4 では明示指定）。
- **`ncx_topk_par.cuh`**: 長文コンテキスト（50K〜128K）時の Wave32 並列 Top-K による大幅高速化。
- **単一パス `HipActBuf` + 融合 `g_in`**: 素の Decode スループットを底上げ。
- **`NCX_SERVE_SUPER=1`（重要発見）**: 上流 `ncx_serve.inc` では P15 サーバー向けスーパーバッチが **AMD HIP だけ既定 OFF**（CUDA は既定 ON）になっているため、`NCX_SERVE_SUPER=1` ＋ `--ram-gib` 全量 pinned 指定で本番 `serve` の 16K〜90K Prefill の PCIe 転送量を **1/3.5〜1/6** に圧縮し、53K 実 API Prefill を **`1,771 → 2,252 tok/s`（+27.2%）** へ引き上げ。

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
- `GSQ-RCO` の `IQ2_S` および `IQ3_XXS` に含まれる全 6 コーデック（`IQ2_S`, `IQ3_XXS`, `IQ2_XS`, `IQ2_XXS`, `IQ3_S`, `IQ1_M` — いずれも **全 28 MoE 層 / 56 テンソル 100% カバー**、W1/W2 独立ディスパッチ）を RDNA4 特化：
  - 各コーデックの LUT（1〜8 KiB）を **LDS 常駐化**し、グローバル LUT ランダムギャザーを完全解消。
  - **Half-Warp 協調 3〜5 ロード**＋`permlanex16`/`v_perm_b32` で superblock あたりの VMEM 命令数を最大 1/24 に圧縮。
  - サブスケール `(2*sc4 + 1)` を 128 要素単位で **厳密 `int32` 累積**し、`xsc` ロードと FP32 変換を 1/4〜1/8 化。
  - **W1 エピローグへ `act_relu2 + (fwht128) + quant128` を完全融合**（`sc.h` 160 MiB 往復と `k_expert_act_q8_hip` 廃止）。
  - レイヤ先頭 1 回の **`zb` 事前 INT8 量子化**（`sc.h` 先頭再利用で追加 VRAM 0 B）＋ `KT=256` ステージング＋ **3-Bucket（`NT_M = 1, 2, 4`）**。
- **効果（純 GPU 計算）**: `x_w1` **`0.215 → 0.105 ms/tok`（2.05×）**、`x_w2` **`0.155 → 0.060 ms/tok`（2.58×）**

### 4. Zen 3 CPU エキスパート最適化（`build/build_ncx.py`）
- AVX2 CPU エキスパート TU へ `-mbmi -mbmi2 -mlzcnt -mtune=znver3` を追加。

---

## ベンチマーク比較（RX 9060 XT 16 GB・Ryzen 7 5700X3D・60.7 GiB RAM・PCIe Gen3 x16）

### オフライン `bench`（64K ctx・`prefill_super` ON・全量 pinned）

| ビルド / 量子化 | 4K Prefill | 16K Prefill | 48K (49,152) Prefill | 素の Decode |
|---|---:|---:|---:|---:|
| Stock `0.1.94` (`IQ2_XXS` 参考) | 598.8 tok/s | 835.2 tok/s | ~754 tok/s | 46.09 tok/s |
| `v0.1.94-gfx1200-opt` (v1, `IQ2_S`) | 882.1 tok/s | 1,316.0 tok/s | 1,275.3 tok/s | 44.64 tok/s |
| `v0.1.94-gfx1200-opt2` (v2, `IQ2_S`) | 1,047.5 tok/s | 2,274.5 tok/s | 2,255.3 tok/s | 48.98 tok/s |
| 公式 `0.1.96` (`v0.2.44` バニラ, `IQ2_S`) | — | 1,350.2 tok/s | 1,459.8 tok/s | 52.78 tok/s (hit 90%) |
| **`v0.1.96-gfx1200-opt` (`IQ2_S`)** | **1,064.1 tok/s** | **2,270.4 tok/s** | **2,250.6 tok/s** | **51.21 tok/s** (hit 82%) |
| **`v0.1.96-gfx1200-opt` (`IQ3_XXS`)** | **1,017.5 tok/s** | **2,268.0 tok/s** | **2,267.7 tok/s** | **51.58 tok/s** (hit 87%) |

### 本番ライブ API 実測（128K ctx + DMTP-5 + `NCX_SPEC_SAMPLED=1` + `NCX_SERVE_SUPER=1` + Vision CPU）

| テスト項目 | `0.1.94-opt2` (`IQ2_S`) | `0.1.96-opt` (`IQ2_S`, Super OFF) | **`0.1.96-opt` (`IQ3_XXS`, Super ON + Pinned)** | 精度検証 |
|---|---:|---:|---:|---|
| 400 tok コード解説 (`T=1.0`) | *(DMTP 非対応)* | Dec 65.0 tok/s | **Dec 62.5 tok/s** (900 tok 連続 **65.0**) | 品質良好 |
| 17.5K Needle (`T=0`) | PP 1,760 / Dec 67.8 | PP 1,826 / Dec 77.8 | **PP 1,867.3 (9.37s) / Dec 60.5〜69.2** | 完全一致 **PASS** |
| 53.2K Needle (`T=0`) | PP 1,783 / Dec 59.6 | PP 1,841 / Dec 72.7 | **PP 2,252.2 (23.64s) / Dec 70.6** | 完全一致 **PASS** |
| 53.3K 追撃ターン (`T=1.0`) | — | Dec 91.8 tok/s | **Dec 75.9〜94.3 tok/s** | 正常・高速 |
| セッション切替復帰 (17.5K) | 合計 0.668s / Dec 84.3 | — | **復元 30.9ms / Dec 91.9 tok/s** | 完全一致 **PASS** |
| **実運用 114 req 平均** (76K avg in) | — | — | **Dec 77.0 t/s (max 140.7) / PP 1,771 t/s (max 2,232)** | 安定稼働 |

---

## パッチ適用・リビルド手順

```bash
# 1. 上流 Strata v0.2.44 の対象コミットを取得
git clone --filter=blob:none --no-checkout https://github.com/Niko1221/Strata.git
cd Strata
git checkout 464a7bde8

# 2. 追加カーネル配置とパッチ適用
cp /path/to/kernels/ncx_hip_gdp_wmma.cuh engine/src/nemochonk/ncx/
cp /path/to/kernels/ncx_hip_dsa_wmma.cuh engine/src/nemochonk/ncx/
cp /path/to/kernels/ncx_hip_iq2s_wmma.cuh engine/src/nemochonk/ncx/
git apply /path/to/patches/strata-nemochonk-rdna4-wmma.patch

# 3. ビルド（build/build_ncx.py 内の ROCM / REPO パスを環境に合わせて調整）
python3 /path/to/build/build_ncx.py --force
```

---

## 推奨環境変数・A/B テスト用フラグ

| 環境変数 | 推奨 / 動作 |
|---|---|
| `NCX_SPEC_SAMPLED=1` | **推奨**：`T>0` サンプリング時にもロスレス DMTP-5 投機デコードを有効化（16 GB RDNA4 で実運用 Decode 70〜140 tok/s） |
| `NCX_SERVE_SUPER=1` | **推奨**：HIP 版 `serve` で P15 サーバー向けスーパーバッチを有効化（53K 実 API Prefill +27%・PCIe 転送 1/3.5 化） |
| `NCX_GDP_SCAN=3` | RDNA4 GDP Chunk-16 WY WMMA をスキップし、上流 wave スキャン `k_gdp_scan_wave` へフォールバック（`=2` でスカラー版） |
| `NCX_WY_SUB=4..64` | GDP WY ワークスペースのサブチャンク数を指定（既定 `4` = 3.54 MiB < 4 MiB L2） |
| `NCX_DSA_WMMA=0` | カスタム RDNA4 DSA Indexer / MQA WMMA を無効化し、上流版へフォールバック |
| `NCX_IQ2S_FAST=0` | 全 6 コーデック高速 MoE Grouped Prefill を無効化し、上流 `k_expert_iq_w1/w2_wmma_hip` へフォールバック |
| `NCX_PROF=1` | レイヤー・カーネル別プロファイル出力を有効化（※有効時は `prefill_super` がオフになります） |

---

## ライセンス

- 上流 [Niko1221/Strata](https://github.com/Niko1221/Strata) および本リポジトリの追加コード・パッチは **MIT License**（[LICENSE](./LICENSE)）です。
- GitHub Release に添付されたビルド済みバイナリに含まれるサードパーティコンポーネント（`zstd-dec` / `stb_image`）のライセンス条項は [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md) を参照してください。
