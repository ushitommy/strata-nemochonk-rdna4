# Strata NemoChonk RDNA4 (`gfx1200`) Prefill WMMA Optimization

[Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.42` / `ncx 0.1.94`, commit `64056e7`) の **Mistral 5 NemoChonk-Nano-95B-A7B** 向け HIP バックエンドに対して、**RDNA4 (`gfx1200` / AMD Radeon RX 9060 XT 16 GB)** ネイティブの **BF16 WMMA Prefill カーネル**を追加した最適化パッチおよびビルド・テスト一式です。

- **16K Prefill**: `835.2 → 1,418.9 tok/s` (**+69.9%**, `IQ2_XXS`) / **`1,316.0 tok/s`** (`IQ2_S`)
- **48K Prefill**: `~754 → 1,379.1 tok/s` (**+82.9%**, `IQ2_XXS`) / **`1,275.3 tok/s`** (`IQ2_S`)
- **Decode（DMTP-5 自動 ON）**: `54〜80 tok/s`（128K ctx + Vision CPU + ホスト RAM 会話キャッシュ 8 GiB）
- **追加カーネル 4 本すべて VGPR/SGPR スピル 0**・Needle-in-a-Haystack（17.5K / 53.2K）完全一致確認済み

---

## 背景とボトルネック分析

RX 9060 XT 16 GB 上で公式 `0.1.94` の 16K Prefill を `NCX_PROF=1` で計測した結果、PCIe 帯域（14.1 GB/s 中 1.9 GB/s のみ使用）ではなく、**CUDA 専用の BF16 Tensor Core カーネル 2 種が `#if !defined(STRATA_USE_HIP)` で無効化されていたこと**が主要ボトルネック（全体の 54.7%）でした。

| 処理 | Stock `0.1.94` (16K) | 最適化後 (16K, `IQ2_XXS`) | 高速化倍率 | 実施内容 |
|---|---:|---:|---:|---|
| `g_scan` (GDP) | 0.450 ms/tok (37.9%) | **0.133 ms/tok** | **3.38×** | Chunk-16 WY スキャンを RDNA4 BF16 WMMA 化 (`ncx_hip_gdp_wmma.cuh`) |
| `dsa_idx` (DSA Indexer) | 0.059 ms/tok (5.0%) | **0.014 ms/tok** | **4.21×** | Indexer スコア計算を RDNA4 BF16 WMMA 化 (`ncx_hip_dsa_wmma.cuh`) |
| `dsa_mqa` (DSA MQA) | 0.141 ms/tok (11.9%) | **0.097 ms/tok** | **1.45×** | Sparse/Dense MQA Prefill を RDNA4 BF16 WMMA 化（実効 ~247 GB/s ≒ 理論帯域の 77%） |
| `x_w1` + `x_w2` (MoE) | 0.387 ms/tok (32.6%) | **0.314 ms/tok** | **1.23×** | ROCm 10.1 / Clang 24 `--offload-arch=gfx1200` ネイティブビルド効果 |
| **合計 GPU 時間** | **1.186 ms/tok** | **0.694 ms/tok** | **1.71×** | |

### RDNA4 (`gfx1200`) Wave32 BF16 WMMA 仕様メモ（実機検証済み）
- 命令: `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c)`
- `lane = tid & 31`, `l_row = lane & 15`, `hi = lane >> 4`, `l_hk = hi * 8`
- `a`: `A[l_row, k0 + l_hk .. +7]`（8 × `__bf16`）、`b`: `B[l_row, k0 + l_hk .. +7]`（8 × `__bf16`）
- 出力 `d[i]` (`i = 0..7`): `m = hi * 8 + i`（`A` の行）, `n = l_row`（`B` の行）

---

## ベンチマーク結果

**検証環境**: AMD Radeon RX 9060 XT 16 GB (`gfx1200`) / Ryzen 7 5700X3D (8C/16T) / 60.7 GiB DDR4 / PCIe Gen3 x16 / ROCm 10.1

### オフライン `bench`（`--ctx 65536 --vram-gib 15.57`）

| 指標 | Stock `0.1.94` (`IQ2_XXS`) | Opt (`IQ2_XXS`) | **Opt (`IQ2_S`)** |
|---|---:|---:|---:|
| モデルサイズ | 26.21 GiB | 26.21 GiB | **31.71 GiB** |
| 4K Prefill（初回ウォームアップ込） | 598.8 tok/s | 940.3 tok/s | **882.1 tok/s** |
| 16K Prefill | 835.2 tok/s | 1,418.9 tok/s | **1,316.0 tok/s** |
| 48K (49,152 tok) Prefill | ~754 tok/s | 1,379.1 tok/s | **1,275.3 tok/s** |
| 素の Decode（DMTP-5 なし） | 46.09 tok/s | 46.47 tok/s | **44.64 tok/s** |

### ライブ API 実測（128K ctx / DMTP-5 ON / Vision CPU / `--conversation-cache-mib 8192`）

| テスト項目 | Opt (`IQ2_XXS`) | **Opt (`IQ2_S`)** | 精度・検証 |
|---|---:|---:|---|
| VRAM ホットエキスパート常駐 | 6,846 (48% / 期待ヒット 85%) | 5,447 (38% / 期待ヒット 77%) | 両方 DMTP-5 自動 ON |
| 短文日本語 (`temp=1.0`, `medium`) | Dec 56.1 tok/s | **Dec 54.5 tok/s** | 自然な日本語・思考制御 OK |
| 17.5K Needle (`temp=0`) | PP 1,415.6 / Dec 56.9 tok/s | PP 1,218.7※ / **Dec 66.5 tok/s** | 完全一致 **PASS** |
| 53.2K Needle (`temp=0`) | PP 1,389.3 / Dec 75.5 tok/s | **PP 1,301.9 / Dec 71.5 tok/s** | 完全一致 **PASS** |
| セッション切替 → 17.6K 復帰 | **41.7 ms 復元**（合計 0.726 s） | 同左（8 GiB / 12 スロット） | 完全一致 **PASS** |

※17.5K は初回 hipBLAS ウォームアップ込み。

---

## リポジトリ構成

```text
.
├── kernels/
│   ├── ncx_hip_gdp_wmma.cuh              # RDNA4 BF16 WMMA Chunk-16 WY GDP Prefill
│   └── ncx_hip_dsa_wmma.cuh              # RDNA4 BF16 WMMA DSA Indexer & MQA Prefill
├── patches/
│   └── strata-nemochonk-rdna4-wmma.patch # Niko1221/Strata@64056e7 向け接続パッチ
├── build/
│   ├── build_ncx.py                      # ROCm 10.1 / gfx1200 並列増分ビルドスクリプト
│   └── ocml_shim.h                       # Clang 24 + Ubuntu ROCm headers 互換シム
├── tests/
│   ├── test_wmma.hip                     # gfx1200 BF16 WMMA レーン配置の実機検証
│   ├── test_gdp_wy.hip                   # GDP WY-c16 WMMA 数値一致テスト (1)
│   ├── test_gdp_wy2.hip                  # GDP WY-c16 WMMA 数値一致テスト (2)
│   └── test_dsa_wmma.hip                 # DSA Indexer / MQA WMMA 数値一致テスト
├── config/
│   ├── nemochonk-0.1.94-iq2s.example.json
│   └── strata-nemochonk-0.1.94-iq2s.service.example
└── LICENSE                               # MIT License (Strata 準拠)
```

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
git apply /path/to/patches/strata-nemochonk-rdna4-wmma.patch

# 3. ビルド（build/build_ncx.py 内の ROCM / REPO パスを環境に合わせて調整）
python3 /path/to/build/build_ncx.py --force
```

ビルド済みバイナリ（`strata-nemochonk-gfx1200-opt`）は **GitHub Release (`v0.1.94-gfx1200-opt`)** にも SHA-256 チェックサム付きで添付しています。

---

## A/B テスト・フォールバック用環境変数

| 環境変数 | 動作 |
|---|---|
| `NCX_GDP_SCAN=2` | GDP Chunk-16 WY WMMA を無効化し、スカラー版 `k_gdp_scan_prompt` へフォールバック |
| `NCX_DSA_WMMA=0` | DSA Indexer / MQA WMMA を無効化し、ポータブル版へフォールバック |
| `NCX_PROF=1` | レイヤー・カーネル別プロファイル出力を有効化 |

## ライセンス

上流 [Niko1221/Strata](https://github.com/Niko1221/Strata) と同じく MIT License です。
