# W61 DS41 長上下文 indexer top-k：離線歸因

**先不做原型，不改 kernel。** 在 `w61-radiance-topk` 的固定基底 `87b3b1eca4965cb082a2a5362de1a4c64a2f9c7c`，重播了既有 launch 形狀，並量化 selector 每階段的資料量。沒有找到可把長窗 decode 的 score、tile select/gather、final select 分開且對回 round 關鍵路徑的實測。這是證據不足，不是判定 selector 不熱。W66 [比較 #1](../../../w45-r9700/RADIANCE-COMPARE-20261211.md) 的兩個想法都先擱置，不與同時進行的 indexer scratch 共用或整合分支混測。

## 可用量測與缺口

| 來源 | 觀察 | 能回答什麼 |
|---|---|---|
| [KDEC §3、§7](../tools/dsv41-hip/exl3/KDEC.md)，`b010ee4ae317`，2026-10-20，`CONTEXT=8192`、TP2 HIP graph、單串流 | drafts-off rank 1、765 rounds 的歷史 trace 摘要：indexer 混 compressor/Engram/misc 約 **0.42 ms/token**，整輪 traced **32.38 ms**，untraced **30.75 ms**；原 trace 記在兩機的 `~/tfp/kdec/prof/bud-p-{off,on}/`，本機未找到。 | 短窗的混合項，不是 selector 計時。8K 此路徑無 `_gather_tiles`，不能外推 512K。 |
| W61 `tier-s/run-drx3-1211-1133/verify-{C,C2}.txt.bench`、`verdict.txt` | 解析實際 JSONL：單串流 drafts-off C/C2 **33.17 / 33.35 tok/s**、`ms_round` **30.145 / 29.985**；code **73.74 / 73.84 tok/s**。C 的 11K/22K prefill 中位 **1346 / 1390 tok/s**。 | 整體請求和 prefill；沒有 kernel、bucket、layer 或 per-round P99 歸因。配置支援 512K 不代表這些 decode 輸入曾到 512K。 |
| [`aux.hip:33–41`](../zig/kernels/hip/dsv41/aux.hip#L33)；[`x_topk_perf.py`](../tools/dsv41-hip/tri/x_topk_perf.py)、[`x_hipindex_perf.py`](../tools/dsv41-hip/tri/x_hipindex_perf.py) | 註解的 **7.5 ms** 是舊固定八輪、thread-0 掃 histogram 的 port，2048 rows × 1K keys；現有腳本也是 2048-row 合成微測。`x_topk_perf.py` 雖描述 pruning，迴圈只計 `topk_i64` 和 `_topk_finish`，沒有跑 tile select/gather；另一支只計 prefill score。 | 不能當本版小 `R` decode 時間。沒有找到這兩支對應的本機計時輸出。 |
| [launches.json](../zig/src/families/dsv41/fixtures/launches.json) 與 [derived_launches.json](../zig/src/families/dsv41/fixtures/derived_launches.json) | 有 rank-0 歷史 launch、grid、shape/stride、constexpr，另有由規則產出的補充形狀。`round:r2:b262144` 同時有 gather 與 pool-only score 兩條路的記錄。 | 可重播 wrapper ABI，沒有 score/key/tmax/cblk 張量內容、實際 `vis`、device timestamp、順序或頻次資料。`derived` 不是新實測。 |

查找範圍：W61 `probe/`、`tier-s/`、`hot/` 等本機收據、W45、既有 DS41 review/loop 工作檔，以及 W66 scratch 和 StrixFold perf checkout 的相關檔名／內容；W45 的 CSV 主要是 helper 實驗，W66 命中的計數器 CSV 是 fork 的 EXL3 prefill，不是此 selector。以 `rg -i` 查 `round_clock_us|round_launches|topk_i64_ms|_gather_tiles|tf_ds_aux_topk_i64|tf_ds_aux_index_rows|_index_score_cand`，W61/W45/DS41 review 與 loop 的 log/CSV/JSON(L)/TSV/bench 無符合（排除原始碼 worktree）。沒有找到 512K 實際選取資料可 replay，因此沒有聲稱測得有效候選保留率、radix digit 數、selector µs、帶寬或 round P95/P99 佔比。

## 三段路徑與兩種「候選」

1. **Score／鍵編碼。** [`round.zig:634–637,708–760`](../zig/src/families/dsv41/round.zig#L634)：`n=bucket/ratio`，bucket 由最深 row 的 `pos+1` 取 2 的冪後受 cap 限制；`vis` 與 `cbase` 仍逐 row。非來源層 `n<=512` 走 `iotaVis`，不評分。其餘 decode 走 Triton `_index_score` 或 `_index_score_cand`；來源層先寫 FP32，也要把 pool 獨立算出，再 `_score_keys` 寫 int64 keys 及所需 tmax。`_index_score_cand` 已依 `cblk` 只算 pool，並非先算全窗再用 bitset 過濾。[`aux_index.hip:1–16`](../zig/kernels/hip/dsv41/aux_index.hip#L1) 的 h32/d128 WMMA 是 **score**（可順便出 keys/tmax），`tri_index.indexScore` 須無 base、非 rowwise、FP4 才能走這條；有 `cbase` 的 trunk decode 不走它。[`prompt.zig:1080–1132`](../zig/src/families/dsv41/prompt.zig#L1080) 的 keyed 前置層可以走 WMMA/`_index_score_rows` 後接 tile pruning；來源與後置層走 FP32 scores、建／套 pool 和 `ops.topkIndices`，不是 decode 的 pool-only 路徑。
2. **Tile select／gather。** [`tri_index.zig:143–170`](../zig/src/families/dsv41/tri_index.zig#L143)：`n>4096` 且 `ceil(n/64)>k` 才 gather（`k=512` 時是 `n>32768`）。以 int64 maxima 選 `k` 個 64-key tile；top-k 輸出的 `tpos` 是最大值對應的原始 key 位置，gather 用 `tpos//64`。`nt` 為合形狀的 2 的冪且 ≤4096 時，tile 選擇是 `_topk_sel`；否則先 `aux.topk_i64` 再 `_topk_finish`。`_gather_tiles` 固定輸出 `k*64` slots，尾端或無效 tile 補 `INT64_MIN`；`DEAD_PAD` 可讓整塊 past-tail 不寫 keys，其 tmax 用同一哨兵，不能去讀那些未寫的 keys。這些是 **64-key selectors 的 tiles**，不是下面的 8-key pool blocks。
3. **Final select。** [`prompt.torchTopk`](../zig/src/families/dsv41/prompt.zig#L1129) 是 wrapper 名稱，HIP 實際為 [`ops.topkI64`](../zig/src/families/dsv41/ops.zig#L123) → [`tf_ds_aux_topk_i64`](../zig/kernels/hip/dsv41/aux.hip#L33) → `_topk_finish`。radix 一 row 一個 1024-thread CTA；`n<=32768` 原始碼把每 thread 最多 32 個 keys 存成區域陣列，在 digit 間沿用，超出才逐 digit 重讀。這不是已確認的暫存器配置或 occupancy。32K gathered 和 16K pool-only 都在此範圍，不能以「整窗每輪重讀」估算。來源層另有 `tf_ds_aux_topk_indices` 選 FP32 **block maxima**，每 row 固定八次 histogram 再一次輸出掃描；prefill 的非 keyed final 也使用這顆，但輸入是 FP32 **scores**。同名 kernel 要靠 call site、寬度與 k 歸類，不可全算進 final。

8-key pool 規則見 [`aux.hip:253–326`](../zig/kernels/hip/dsv41/aux.hip#L253) 與 [`round.zig:719–754`](../zig/src/families/dsv41/round.zig#L719)：`n<=16384` 用 `candFast` 的 u8 mask；較寬用 `blockMax → topkIndices(k=2048) → poolPick` 的 i32 block 列表（依 block ID 排序，拒收不滿足 `max > -inf` 的項目，空位為 `-1`），後置層 `_index_score_cand` 直接使用它。`vis>0` 的最新 block `(vis-1)//8` 在 mask 強制保留，在 maxima 被設 `+inf`（`vis=0` 無此 block）；不應替換 pool 的比較、pin、NaN／無效槽行為。鍵排序負零視同正零、分數同分選較小的原始位置；final `cidx` 是 int64 升序位置再將 `idx>=vis` 變 `-1`，不是 score 順序。`vis`、`cbase`、短 row、跨 seq 和補位哨兵都要逐 byte 保留，不能只比集合或只比 reply。

## 重播及流量（B，非 GPU 計時）

`python3 -B tools/dsv41-hip/tri/w61_topk_geometry.py` 在 2026-12-11 JST 執行成功；輸出 **35** 筆，5 筆 fixture（3 recorded、2 derived）、30 筆假設 shape，`strace` 觀測無 KFD/DRM/HIP runtime 開啟。主要收據：

| 輸入；R | `n` / `nt` | Tile select | Gather 寫入總 B | Final `n` / int64 輸入總 B |
|---|---:|---|---:|---:|
| recorded decode `b262144`；2 | 131072 / 2048 | fused | 524288 | 32768 / 524288 |
| recorded prefill；496 | 33792 / 528 | radix + finish | 130023424 | 32768 / 130023424 |
| recorded decode `b262144` pool-only；2 | 262144 / — | — | 0 | 16384 / 262144 |
| derived decode `b32769`；16 | 32769 / 513 | radix + finish | 4194304 | 32768 / 4194304 |
| synthetic 512K 前置（ratio 2）；1 | 262144 / 4096 | fused | 262144 | 32768 / 262144 |
| synthetic 512K 來源（ratio 1）；1 | 524288 / 8192 | radix + finish | 262144 | 32768 / 262144 |
| synthetic 512K 後置（ratio 1）；1 | 524288 / — | — | 0 | 16384 / 131072 |

- 在全可見、tile 不跨尾界的模型中，pruned 每 row 跑一次 gather：keys 讀 **256 KiB**、cand 寫 **256 KiB**，再由 final 讀 **256 KiB**；未計 tpos/vis、radix `top` 寫和 finish `top` 讀／`cidx` 寫。短 row 或 partial tile 下實讀可低，gather 寫仍固定。512K 的 32K slots 相當於前置全寬的 **1/8**、來源 **1/16**；後置 16K slots 是 **1/32**。是 slots 並非有效候選比例，也不是 DRAM 流量（未測 coalescing、cache 或 spill）。512K ratio 1 的 pool 表現為 65536 個 8-key blocks 中最多 2048 個；dense u8、全寬 bitset、既有緊湊 i32 list 分別是 **65536、8192、8192 B/row**。把長窗 list 換成 bitset 並不減 payload，並且不能代替 `_gather_tiles` 的另一層 tile 選擇。
- 以 `68 B`/FP4 key（64 B codes + 4 B scales）算全可見單列的 **邏輯資料**，512K 前置／來源／後置每層分別 **17 / 34 / 1.0625 MiB**；未計 Q/W、重用，也不是硬體 throughput。來源層選 65536 個 block maxima 的固定 9 次 fp32 掃描又是 **2359296 B/row** 的邏輯讀取，不能和 final 混算。`n=32769` 一過門檻就可多出 tile select/gather 而 final 仍接近原寬度；512K 時則不同。這兩種 shape 都值得取樣，不能由 bytes 推延遲。
- `R=4` 的計數可由程式直接重跑；它是四列**同 bucket**，不是四個 512K 請求可同時塞進現有 shared pool。對照 workload 用一個接近 cap 的序列加短序列，須先確認總 pool 餘量，再記實際 `R`、`vis` 和 `cbase`。

CPU-only Zig 0.17.0 launch conformance，2026-12-11 JST，exit 0、**10/10**（包括 `_index_score[_rows/_cand]`、`_score_keys`、`_topk_sel`、`_gather_tiles`、`_topk_finish`、`aux.index_rows` 分流）。`tri.conform` 驗證 recorded 與 derived 的 wrapper dispatch；`noTopK` 是空 callback，無真 GPU selector、數值或輸出 parity。原樣重跑：

```sh
set -eu
z="$HOME/opt/zig-0.17.0/zig"
tmp=$(mktemp -d "$TMPDIR/w61-topk.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
"$z" translate-c zig/kernels/hip/dsv41/abi.h > "$tmp/dsv41_abi.zig"
"$z" test -j2 --cache-dir "$tmp/cache" --global-cache-dir "$tmp/global" \
  -lc --dep gpu -Mroot=zig/src/families/dsv41/tri_index.zig --dep dsv41_abi \
  -Mgpu=zig/src/gpu/hip_facade.zig -Mdsv41_abi="$tmp/dsv41_abi.zig"
```

## 下次最小量測（未執行，僅限另行授權的隔離雙 rank）

使用同 pin 的既有 HIP binary/kit、離線 tokenizer 產生且固定的 `--requests` JSON（`{"requests":[{"name":...,"prompt":[...],"max_tokens":...,"temperature":0}]}`），先用 1 stream、drafts off、helper off。兩個獨立 rank 環境各以如下同一命令啟動（rank 1 和 0 各代入 `$RANK`；其餘全取隔離組配置，勿用 production cache、port 或 service）。先錄 11K/22K、跨 65536 bucket 與 near-512K，保持 decode 有足夠餘裕；第二組才用 4 串流且總長不超共享池。單請求檔每次保證 decode 不跨未宣告 bucket；P99 至少取 1000 個 warm rounds（跨重複樣本），實際 round/accept 數另存。

```sh
env -u TF_DS_R9700 -u TF_DS_R9700_PROBE -u TF_DS_DRAFT_EXPERTS \
  TF_DS_CLOCK_MARKS=1 /opt/rocm/bin/rocprofv3 \
  --kernel-trace --memory-copy-trace --output-format csv \
  -d "$TRACE/rank$RANK" -- "$BIN/tf-dsv41-lanes" \
  "$MODEL" "$ISOLATED_CACHE" "$RANK" 2 "$MASTER" "$PORT" "$KIT" \
  --hip-kit "$HIP_KIT" --engram "$ENGRAM" --token-map "$TOKEN_MAP" \
  --requests "$REQ" --parallel "$PAR" --streams "$PAR" \
  --pool "$POOL" --context 524288 --drafts 0 --graphs 0 --profile 2
```

同 payload 補 `--graphs 1 --profile 0`、無 `TF_DS_CLOCK_MARKS`／profiler 的 baseline，再用 profiler 單獨抓暖 graph node，確認實際 graph 命中及 trace 開銷；`a_q→a_idx` 包括 projection/cache update 等雜項，只可作 coarse sanity check。trace 中 `_embed_init` 起點依實際層序與 `cidx→sparseAttn` 對齊；若同名 radix 仍無法辨認，最小改動只在隔離 instrumentation 分支：**host** 在 `round.attention` 記錄 `(rank, round_id, layer, R, bucket, n, k, branch)`（`vis/cbase` 取已有 host glue），並在 `tri_index.topkSelectPruned` 的 `topkSelect(tmax)`、`_gather_tiles`、`topkSelect(cand)` 前後各放同 stream 計時 event；在 `_index_score[_cand]`/`scoreKeys`、source pool 三步和直接 final 的呼叫點各別記 start/stop，排除 prefill、capture、warmup。事件只在 eager 診斷，round 結束統一讀取，不逐段同步。若要有效候選率另用非計時單輪擷取 `keys/tmax/tpos/cblk/vis/cidx`（勿讀 `DEAD_PAD` 未寫 tile）；記非哨兵值與決勝 digit 分布，不能用 shape 代替。若跨機時計未校準，用各 rank 的同域 span 與 host round/collective 依賴比對，不直接減兩機絕對 timestamp，也不加總雙 rank 的 GPU duration。

建議啟動門檻（待 owner 確認，非目前量測）：同組 warm A/A 先定噪聲，只有其中一段在長窗尾端（以 round 為單位，兩 rank 依賴對齊）可重現地佔關鍵路徑、達 round P99 的 5% 且超過 A/A 抖動，才考慮對應的獨立 A/B。若熱的是 score 或 8-key pool 的 FP32 選擇，不以它授權改 64-key gather 或 final selector。若 tile/gather 熱才檢查 keep 表示法；若 final radix 熱才檢查 chunk+merge，不能共用一個變因。既有 `TRI_WORK="$TRI_WORK" TRI_GPU_LOCK=1 "$PY" tools/dsv41-hip/tri/t_index.py` 可查 gather／合成參考，`t_pruned` 的 final 用 NumPy，不是 end-to-end GPU parity；同套 `t_native.py` 才獨立查 native radix／padding。未來各 A/B 仍需各自以真張量驗相同候選、最新 block、跨 chunk 同分、部分及全 past-tail、`vis=0`、負零、候選不足、多 row/seq 和 `cidx` bytes，再以同配置的 logits SHA、greedy output、fail/replay、helper on/off 及短窗無回歸收尾。本輪只交分析與離線收據，沒有 S1/Z13 執行、kit/production 變更或 push。
