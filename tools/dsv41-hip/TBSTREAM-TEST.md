# tbstream：Owner 在場硬體測試協定

**狀態：未執行。** HIP 目標未在本卡編譯：開發主機沒有 ROCm；S1 的
HIP 建置必須等 Owner 安排 DS41 停機窗口。主機 socket／假 GPU 測試只驗證
使用者空間的資料、序號與取消，不代表驅動、GPU coherent memory、graph replay
或 USB4 效能已通過。

本協定不改預設核心、不更新 MOK、不自動重設 configfs／驅動，也不允許無人在場
重試卡死的四串流。步驟內的命令是待執行操作，不能把文件當成執行收據。

## 0. 現場前置與紀錄

**需要 Owner 在場動手：是。** Owner 要能碰到兩台電源與兩條線；Z13 沒有 KVM。
先約定最長停機時間及回退負責人。S1 是 rank 0、LAN `192.168.71.53`；Z13 是
rank 1、LAN `192.168.71.155`。以下 shell 命令在標示的主機本機執行；`sudo`
代表 Owner 使用既有本機權限，禁止把密碼貼進紀錄。

每台先建立自己的紀錄目錄，記下完整 boot ID、核心、目前部署、設定 SHA、服務狀態
和 MemAvailable。`OLD` 必須取本次現場值，不能沿用歷史腳本的舊版本常數。

```bash
export EVIDENCE=$HOME/tfp/run/tbstream-acceptance
mkdir -p "$EVIDENCE"
date -Is | tee "$EVIDENCE/start-time.txt"
uname -r | tee "$EVIDENCE/kernel-before.txt"
cat /proc/sys/kernel/random/boot_id | tee "$EVIDENCE/boot-before.txt"
readlink -f "$HOME/tfp/deploy/current" | tee "$EVIDENCE/deploy-before.txt"
sha256sum "$HOME/tfp/run/conf/my.conf" | tee "$EVIDENCE/conf-before.sha256"
cp -p "$HOME/tfp/run/conf/my.conf" "$EVIDENCE/my.conf.before"
free -h | tee "$EVIDENCE/memory-before.txt"
```

保留目前視覺設定；不要用 `my.conf.pre-singlelink-20261127` 蓋回現行檔。
實驗使用另一份 conf 和獨立 RUN_ID，不移動 production `current` symlink。
先確認兩台的 production conf 原始 bytes 相同，並保留可用的原部署。

**失聯時如何判斷：** 尚未開始重開機卻無 LAN／本機 console 回應就是停止條件；
不能以 USB4 IP 不通判斷主機死亡。先由 Owner 看本機 console，不進下一步。

## 1. 停 DS41、暫停兩端 watcher

**需要 Owner 在場動手：是。** 兩台都先放旗標，再停各自服務與容器內既有 rank。
歷史流程來源：`~/.hermes/ops/usb4-overnight-20261127/scripts/ds41-upgrade-main.sh`
的 `stop_ds41`；不要直接執行整支歷史升級腳本（它帶有舊 commit、current 切換與回退）。

```bash
# Both hosts
touch "$HOME/fn-watch.disabled"
# S1
systemctl --user stop ds41-rank0.service
podman exec strixfold bash -lc 'cd ~/tfp/deploy/current/tools/dsv41-hip && RUN_ID=ds41-prod TF_SERVE_CONF=$HOME/tfp/run/conf/my.conf ./serve-rank0.sh stop'
systemctl --user is-active ds41-rank0.service
# Z13
systemctl --user stop ds41-rank1.service
podman exec strixfold bash -lc 'cd ~/tfp/deploy/current/tools/dsv41-hip && RUN_ID=ds41-prod TF_SERVE_CONF=$HOME/tfp/run/conf/my.conf ./serve-rank1.sh stop'
systemctl --user is-active ds41-rank1.service
# Both hosts: inspect, do not blindly kill a matching process
pgrep -a -x tensorfold-nati || true
pgrep -a -x tf-dsv41-lanes || true
free -h
```

兩個 unit 均須 inactive、兩個 rank 均不在、GPU lock 無舊 holder，才准建置或重開機。
`fn-watch.disabled` 不是 GPU lock；GPU 工作仍須持有 `/var/tmp/halo-gpu.lock`。

**失聯時如何判斷：** 不知道 stop 是否完成就不建置、不部署、不重開另一台。
Owner 由 console 查 unit／rank／lock；保留旗標，先恢復可觀測性。

## 2. 在 S1 的 strixfold 容器建置、驗證、封裝

**需要 Owner 在場動手：是。** 這一步在 DS41 停機後、仍在 stock 核心時進行。
將已審查的本地 commit 以 bundle／封存交給 S1 的 `~/tfp/src/TensorFold`，檢查完整
commit 與乾淨工作樹。不要拉另一個 HEAD 代替驗收 commit；不需要修改 remotes。
記下 `C`（完整 SHA）與 `C12`，後續兩台都用同一組值。

```bash
# S1, inside the existing strixfold container
podman exec -it strixfold bash
set -euo pipefail
cd ~/tfp/src/TensorFold
test -z "$(git status --porcelain --untracked-files=no)"
C=$(git rev-parse HEAD)
C12=${C:0:12}
printf '%s\n' "$C"
tools/dsv41-hip/zig_build.sh install
tools/dsv41-hip/zig_build.sh test test-dsv41-hip-host native-hip dsv41-hip-gpu-test -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151
tools/dsv41-hip/run_gpu_tests.sh
# Package beside production; do not change ~/tfp/deploy/current.
OLD=$(readlink -f "$HOME/tfp/deploy/current")
tools/dsv41-hip/deploy_rank0.sh --host local --dest "$HOME/tfp/deploy-tbstream" --native zig-out/native-hip --bin-commit "$C" --ds-kit "$OLD/ds-kit"
cd "$HOME/tfp/deploy-tbstream/$C12"
sha256sum -c --quiet SHA256SUMS
```

建置以 `zig_build.sh` 的 scope／CPU／記憶體限制執行，不裸跑另一份 Zig、不在
DS41 旁邊編譯。保留完整 exit status、Build Summary、GPU 測試結果及工具鏈版本。
任何編譯／ABI／GPU 測試失敗都停在這裡，不嘗試用舊 binary 配新 tools。

依歷史升級流程的受限 push key 與 `z13-share` staging 複製整個 deployment，
目的 IP 改為 LAN `192.168.71.155`；不要沿用 trial 無效的 `10.40.x`。
先由 Owner 確認該 key 仍允許此來源走 LAN；權限或路由不通就停，不調整 authorized_keys。
Z13 本機再複製到獨立試驗根，不能覆寫 production 部署。

```bash
# S1 host, after leaving the container; retain the exact C12 from above
rsync -an -e 'ssh -i /home/mesugaki/.ssh/id_ed25519_z13_push -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=8' "$HOME/tfp/deploy-tbstream/$C12/" "z13@192.168.71.155:z13-share/deploy-$C12/"
rsync -a --chmod=Du+w,Fu+w -e 'ssh -i /home/mesugaki/.ssh/id_ed25519_z13_push -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=8' "$HOME/tfp/deploy-tbstream/$C12/" "z13@192.168.71.155:z13-share/deploy-$C12/"
# Z13
mkdir -p "$HOME/tfp/deploy-tbstream"
test ! -e "$HOME/tfp/deploy-tbstream/$C12"
cp -a "/llm/strixfold/z13-share/deploy-$C12" "$HOME/tfp/deploy-tbstream/$C12"
cd "$HOME/tfp/deploy-tbstream/$C12"
sha256sum -c --quiet SHA256SUMS
chmod -R a-w .
```

兩台再讀 DEPLOY.json 的 commit/bin_commit 與檔案清單；逐檔驗 hash，確認 production
`current` 仍等於步驟 0。這是 `ds41-upgrade-main.sh` 的封裝／複製／到站驗證方式，
但刻意不沿用它切 production symlink 或刪除既有部署的動作。

**失聯時如何判斷：** 建置 log 中斷或 scp／rsync EOF 都不等於成功。重新連線後先查
建置實際退出、到站 hash 與部署 commit；不在無證據下繼續。無法確認就回退。

## 3. 一次性試驗核心開機

**需要 Owner 在場動手：是，兩台 console／電源可達。** 來源是 ops `README.md`，
下面是 GRUB entry ID，不是 `/proc/.../boot_id`。先在 console 核對 entry 仍存在，
並確認 Secure Boot 的 MOK `hermes usb4 trial kernel signing 20261126` 仍 enrolled。
私鑰僅在 S1 `~/usb4-kbuild/mok/`；不複製、不匯出、不在此協定重新簽章或更改 Secure Boot。

```bash
# Both hosts
mokutil --sb-state
mokutil --list-enrolled
# S1
sudo grub2-reboot 37d1ae1d945a4fbb9b6a450bbe5dded3-7.3.0-rc5-strix-gpu-bosgame-20261126a
sudo grub2-editenv list
sudo systemctl reboot
# Z13
sudo grub2-reboot f45e14cce01a48df9f27e538cc765bc7-7.3.0-rc5-strix-gpu-bosgame-20261126a
sudo grub2-editenv list
sudo systemctl reboot
```

各台回來後核對 `uname -r` 為 `7.3.0-rc5-strix-gpu-bosgame-20261126a`、完整 boot ID
已變，兩台旗標仍在。trial 的 `00-usb4-trial-guard.conf` 會略過 DS41/FN/NPU user
units；不要為了讓 production unit 啟動而刪 guard。用後面的獨立 rank 腳本測試。
`thunderbolt_net` 被 trial 專用 modprobe 設定擋住，沒有 USB4 IP 是預期行為。

**失聯時如何判斷：** reboot 後 LAN/SSH 預留最多 5 分鐘；以 console 看開機／MOK
畫面。USB4 IP 不通是預期，LAN 也不通才是失聯。到時不自動反覆 reboot；Owner
選 stock entry／現場復原。Z13 無 KVM，不能把遠端 EOF 當成已恢復。

## 4. 建立並確認兩端 stream layout

**需要 Owner 在場動手：是。** 先確認沒有 rank／bench 開著 rings；configfs setup
不是唯讀操作。由 Owner 將 ops 中這兩個既有腳本交到各自主機，逐行檢查後以 root 執行：

```bash
# S1: Owner-approved copy of ops/scripts/trial-s1-streams.sh
sudo bash "$HOME/trial-s1-streams.sh"
# Wait about one minute, then Z13: copy of ops/scripts/trial-z13-streams.sh
sudo bash "$HOME/trial-z13-streams.sh"
```

S1 服務 `0-1.0`／`0-3.0` 是當時拓樸；Z13 的 `[01]-2.*` 名稱每次 boot 可能不同。
腳本應以 `key=stream` 找真實 peer，不能把 `.0`／`.1` 寫死。若沒有 peer 服務，
只依腳本的雙端初建流程處理，**不要在已有開啟者時重新分組或 reset**。
預期 `/dev/tbstream0..3`：線 A = 0/2、線 B = 1/3；S1 線 A 接後方 port 1 ↔
Z13 `0000:c6:00.5`，線 B 接 port 3 ↔ `0000:c6:00.6`。確認 driver 的 layout v2
快照 `/run/usb4stream-layout.json`、live configfs 和 `/dev` 對得上，兩端 selected
indices 的意義相同。保留 describe 輸出與 dmesg；openable 不是成功開啟的收據。
歷史 setup 腳本會截短 stdout，而且沒有 `pipefail`，其 exit 0 不代表每個 setup 步驟成功；
必須另讀完整 JSON 與檢查 live configfs，再進後續 checker。下列 describe 只讀不開 rings：

```bash
# S1
sudo python3 "$HOME/usb4-kbuild/driver/tools/lab/usb4stream_describe.py" --until-stable 5 > "$EVIDENCE/describe.json"
# Z13
sudo python3 /llm/strixfold/usb4-kernel/lab/usb4stream_describe.py --until-stable 5 > "$EVIDENCE/describe.json"
# Both hosts; inspect and retain the complete output
python3 -m json.tool "$EVIDENCE/describe.json"
sudo dmesg --ctime > "$EVIDENCE/dmesg-after-setup.txt"
```

**失聯時如何判斷：** setup 卡住、服務名稱無法對上或出現 quarantined／retained context
即停止；不反覆 open。LAN 活但 USB4 壞是裝置故障，不重啟 DS41 壓過問題。

## 5. 先量原始 stream_mem_bench／pingpong 基線

**需要 Owner 在場動手：是。** 所有測試都在 rank 關閉時雙端配對進行。先單 rail、
雙方向，再由 Owner 決定是否進入 2／4 rail。歷史上 **S1→Z13 四流曾卡死並需重開機**；
任一 timeout／mismatch 後不再連續重試。外層 timeout 不能解除 kernel D-state。

下列一組先以 Z13 接收、S1 傳送，然後交換 send/recv 再做一次；兩端必須都在場。

```bash
# Z13 receiver first
sudo timeout -k 5s 60s /llm/strixfold/usb4-kernel/bin/stream_mem_bench recv /dev/tbstream0 268435456 65536 1
# S1 sender immediately after
sudo timeout -k 5s 60s "$HOME/usb4-kbuild/bin/stream_mem_bench" send /dev/tbstream0 268435456 65536 1
```

要求完成 bytes 相同、`bad_chunks=0`、verification 開啟、兩端 exit 0；保留 gbps／
CPU seconds，不能只看 READY。不得設定 `USB4_BENCH_NONBLOCK=1`。其他 rail 逐條重做，
每輪確認雙端最後 close 都退出。若要並行四流，四組各用獨立 log 與相同 start gate；
只依安裝 driver 的 `docs/BENCHMARKS.md` 操作，不把單流數字相加冒充並行結果。

```bash
# S1 server first
sudo timeout -k 5s 60s "$HOME/usb4-kbuild/bin/pingpong" server /dev/tbstream0 1024 3000 300 10000
# Z13 client
sudo timeout -k 5s 60s /llm/strixfold/usb4-kernel/bin/pingpong client /dev/tbstream0 1024 3000 300 10000
```

再做 64、16384、102400 bytes（3000 次），1048576 bytes（600 次），反向也做。
歷史線 A 單流 p50：64 B 約 16–18 µs，1 KiB 約 19–20 µs，100 KiB 約 195–205 µs，
1 MiB 約 1.64 ms；這不是新後端結果。每輪必須沒有錯誤且兩端正常 close，否則進回退。

**失聯時如何判斷：** 任一端 60+5 秒後仍無退出，先從 LAN 查 PID 狀態／dmesg；
D-state 或連 LAN 都消失時由 Owner 復原。不得用另一輪 open 來探測卡死程度。

## 6. 建立兩端逐位元組相同的試驗設定

**需要 Owner 在場動手：是。** 從步驟 0 的現行 conf 複製為
`~/tfp/run/conf/tbstream.conf`，保留模型／視覺／kit／bundle／記憶體等既有設定。
只在一台編輯，再以 LAN 複製到另一台；不能分別手打後假定相同。以下是需要修改的欄位，
`C12` 用步驟 2 的實際值，並填實際 layout；從一 rail 開始，逐級測 2／4 rail：

```bash
WORLD=2
TRANSPORT=tbstream
TBS_DEVICES=/dev/tbstream0
TBS_RAILS=1
TBS_CHUNK_KIB=64
TBS_DEADLINE_MS=2000
TBS_LAYOUT=/run/usb4stream-layout.json
TBS_CONTROL_IP=192.168.71.53
TP_STRIPE=
COLL_PROXY_STRIPE_KIB=0
DEPLOY_DIR='$HOME/tfp/deploy-tbstream/COMMIT12'
SERVE_HOST=127.0.0.1
GRAPHS=0
COLL_TIME=
LOGITS_SHA=
ROUND_LOGITS_SHA=
BENCH=0
```

`COMMIT12` 是待 Owner 換成真實 commit 的值，不可原樣啟動。
2 rail 用 `/dev/tbstream0,/dev/tbstream1`；4 rail 用 `0,1,2,3` 的完整路徑。
每次只改 rail 數與列表等明確變因，改完兩台都重新驗 raw SHA 和 bytes。
LAN 放行 TP_PORT（預設 29620）與 failure channel `TP_DATA_PORT+10`（空值時
TP_DATA_PORT = TP_PORT+16，即預設 29646）；不是把 tensor 改走 LAN。

```bash
# On both hosts, compare the full output; also cmp files copied to the evidence host.
sha256sum "$HOME/tfp/run/conf/tbstream.conf"
# Inside each strixfold container, from the exact trial deployment:
export RUN_ID=tbstream-r1-eager
export TF_SERVE_CONF=$HOME/tfp/run/conf/tbstream.conf
./serve-rank0.sh check    # S1 only
./serve-rank1.sh check    # Z13 only
```

兩端 `serve_check` 自動執行 tbstream_check.py：必須通過 layout/configfs/access、
memlock（至少 slab，啟動檢查最低 256 MiB）及 bundle/deploy 驗證。正常 checker
不開 rings，**不要加 `--probe-open`**。握手會比對 raw conf SHA、kit/model、
ordered devices／rails／chunk／slots／deadline；差一 byte 就應拒絕。

**失聯時如何判斷：** checker 非 0、hash 不同或 LAN 埠不通就不 start。若 SSH copy
中斷，重新比 bytes，而不是把半份 conf 交給啟動腳本。

## 7. 啟動、冒煙、graph 對照

**需要 Owner 在場動手：是。** 保留兩端 watcher 旗標。用各容器內的獨立部署工具；
不要啟動 production systemd unit，也不要略過 rank 腳本的 GPU lock／idle checks。
兩端採相同 RUN_ID／TF_SERVE_CONF。先起 S1 rank 0，再立即起 Z13 rank 1：

```bash
# S1, inside strixfold, from trial deployment/tools/dsv41-hip
./serve-rank0.sh start
# Z13, inside strixfold, from the same commit's tools
./serve-rank1.sh start
./serve-rank1.sh wait-linked
# S1
./serve-rank0.sh ready
./serve-rank0.sh chat 'Answer with one word: what is the capital of France?' 32
curl -fsS --max-time 5 http://127.0.0.1:18080/health
```

預期兩端 log 宣告 tbstream、相同 rail/slot/chunk，沒有 tcp_host tensor fallback；
`ready` 的 probe 包含 Paris、HTTP 200。先 eager 成功，再 stop **兩端**，將同一份 conf
改 `GRAPHS=1`、`COLL_TIME=`，複製／驗 bytes，換 RUN_ID 重啟。最大 captured head 必須
放得進 COLL_SLOT_KIB；大 prompt 僅在 eager 路徑分段。每個 rail 組態各自保存結果，
4 rail 是獨立高風險 gate，不因 1 rail 成功就視作通過。

**失聯時如何判斷：** READY_TIMEOUT_S 到期、rank 提早退出、exit 70、/health 503、
GPU wait deadline 或對端不再前進，都先停止兩端；不以 HTTP 還能接線表示 collective 健康。
Owner 由 LAN／console 查兩端 PID／GPU／driver，無法乾淨 stop 直接進回退。

## 8. bench ×3、COLL_TIME 與 LOGITS 一致性

**需要 Owner 在場動手：是。** 固定 commit、checkpoint、context、streams、drafts、
prompt cache、提示、溫度與機器負載，先 warm up 一輪不計分，再保存三輪獨立 bench：

```bash
# S1 trial shell, with the run's RUN_ID and TF_SERVE_CONF still exported
./serve-rank0.sh bench
for i in 1 2 3; do
  timeout 600 ./serve-rank0.sh bench || break
  cp "$HOME/tfp/run/serve/$RUN_ID/bench.json" "$HOME/tfp/run/serve/$RUN_ID/bench-$i.json"
done
```

雙線 stock TCP 歷史參考：code 約 **69.5**、prose 約 **38**、prefill 約 **1300 tok/s**。
單線當時約 65.5–66.6／36.6–37.2／1084–1106。記錄每輪、median 與離散，不能拿
不同 prompt／graph／cache／rail 的單次最佳值宣稱加速。首次功能 gate 要求三輪完整，
且 matched baseline 的三項 median 均不下降超過 5%；若未能取得 matched baseline，
效能結論為未確認。此門檻是試驗判準，不是已達成的結果。

COLL_TIME 另開測量組態：兩台 `GRAPHS=0`、`COLL_TIME=sync`，重新核對 conf bytes，
換 RUN_ID，warm up 後同樣 bench ×3，保存 rank0.log 的每種集合通訊 calls／us。
與相同 eager TCP 設定對照；歷史小 all_gather 每次約 **84–120 µs**、每輪約 94 次，
prompt_gather 約 88 次、約 8.8 ms/次。`COLL_TIME=1` 的 enqueue time 不可冒充完整鏈路延遲。

LOGITS 另開 correctness 組態（不計速度）：在兩端相同的 conf 都填 `LOGITS_SHA=1`、
`ROUND_LOGITS_SHA=1`、`FROZEN_TIMING=1`（serve_lib 只將後兩項送給 rank 0），
重新驗 raw SHA／bytes，維持相同固定 prompts、greedy、順序、
冷／熱 cache 狀態、context/streams/drafts。保存完整 completion／token IDs、prompt
logits SHA 及每 round 的 logits SHA。比較 eager vs graph、1 vs 2/4 rail，並與 stock
TCP 同 commit 的獨立對照 run 比較。因 trial 沒有 thunderbolt_net，TCP 對照需在 stock
boot 另跑，不能在 trial 偷改成 LAN TCP 再當成原雙線 baseline。任一 SHA／token 差異
都停止並保存首個不一致位置；byte-only transport 不應改任何 fp32 值。

**失聯時如何判斷：** bench timeout、三輪不足、缺 log／logits 或 rank 重啟都不是通過。
先保留失敗輪，不用後來成功覆蓋；兩端停止、確認裝置可回復後才另建 run。

## 9. 長提示浸泡與故障／關閉驗收

**需要 Owner 在場動手：是，整段都在場。** 選已通過的小組態先浸泡至少 30 分鐘；
用當前 context 可容納、且能跨多個 slot 的固定長提示。8K context 可先將 BENCH_REPEAT
設 650，保留 400 token 回覆空間，先由 tokenize/實際 usage 確認沒有超限；不靠估算強跑。
重複 `serve-rank0.sh bench`，每輪另存編號結果；記錄兩端 MemAvailable、swap/PSI、
dmesg、rank counts、延遲／吞吐隨時間變化。每輪上限 600 秒，結束後停止兩個 rank，
確認 GPU lock 釋放、所有 worker／device opener 退出，再重啟一輪冒煙。

獨立故障 gate：僅在 Owner 明確同意破壞目前試驗後，於一個 in-flight gather 停止
對端 rank，確認另一端有限時間失敗、/health 不再接受推論、後續呼叫保持 poison。
正常 serving 狀態不要拔線；rail loss 的實體測試須另同意並預備重開機。deadline
雙端同錯需要 LAN failure channel 仍活；LAN 也中斷時只要求本地 fail-closed，不能
宣稱雙端一定顯示相同錯誤。exit 70 是無法安全釋放 ownership 時的 fail-stop，不是成功 close。

通過：零錯位／錯序／logits/token 差異，無意外退出／timeout／driver 錯誤，
30 分鐘完整、記憶體不持續惡化、可乾淨停止與 paired reopen。停止後仍有 D-state、
retained/quarantine、無法重開或需重開機才恢復，均記為該組態失敗，不重標為通過。
只有 S1/Z13 原始 log 和部署 hash 可作實機收據，主機假裝置測試不能代替這一項。

**失聯時如何判斷：** 沒有新 request／round 進度超過該輪 deadline 或 600 秒外層上限
即停；勿用 gfx1151 的 gpu_busy_percent 當唯一健康指標。Owner 本機看 console，
無法停止則回退，禁止自動 reset 模組／重新分組後掩蓋原故障。

## 10. 回退與恢復 production

**需要 Owner 在場動手：是，包含可能的實體拔插。** 不管試驗通過或失敗，都先停
兩個獨立 trial rank，保存 log／conf／boot ID／DEPLOY.json／SHA256SUMS／bench／
logits，確認沒有 opener。正常一次性 trial entry 已消耗，**普通重開機**就回原核心：

```bash
# Inside the respective trial tools directories/containers
./serve-rank0.sh stop    # S1
./serve-rank1.sh stop    # Z13
# Both hosts, Owner at console
sudo systemctl reboot
```

回來後核對新 boot ID、stock 核心（當時 S1 `7.2.11-300.fc45.x86_64`、Z13
`7.2.11-100.fc43.x86_64`，以步驟 0 現場值為準）、trial guard 不再抑制服務，
production current/conf 仍等於備份。若曾誤改，先停 DS41，再從本次 `deploy-before.txt`
與 `my.conf.before` 還原，兩台重新比 raw bytes；不要照歷史腳本硬退 `7260ac4ae80a`。

**重要：上次普通重開機回 stock 後線 A 消失，軟體 rescan／重載 tbnet／兩台重開都沒用。**
Owner 拔掉線 A **兩端**，等 10 秒，插回原孔；S1 後方 port 1 ↔ Z13 c6:00.5。
檢查兩線 USB4 都 20 Gb/s、stock thunderbolt_net 與 A/B IP/ping 正常才恢復雙線。
若只剩線 B，用現行保留視覺的 conf 明確設單線（TP_STRIPE 空、COLL_PROXY_STRIPE_KIB=0），
兩台同 bytes；不要把舊的無視覺備份覆蓋回去。不要遠端全斷電 S1：BIOS WoL 未驗證。

```bash
# S1, after stock kernel/link/config checks
systemctl --user start ds41-rank0.service
# Z13
systemctl --user start ds41-rank1.service
# S1, production endpoint on the restored link
curl -fsS --max-time 5 http://10.40.0.2:18080/health
curl -fsS --max-time 5 http://10.40.0.2:18080/v1/models
```

再跑 production probe、bench 並確認 NAS 路由，無殘留 trial process／GPU lock，
兩台服務 active、既有輔助服務恢復後，才在**兩台**移除 `~/fn-watch.disabled`。

```bash
# Both hosts, only after verified restoration
rm -f "$HOME/fn-watch.disabled"
```

**失聯時如何判斷：** stock 重開超過 5 分鐘 LAN 仍不回，Owner 看 console 選 stock；
LAN 活但 A 不見就實體重插，不無限 reboot。production health 未恢復時保留旗標，
宣告恢復未完成並保持人工處理，不把 systemctl start 的 exit 0 當成服務已健康。

## 11. 全程停止條件與收據

**需要 Owner 在場動手：是。** 任一時刻 Owner 離場／停機預算到期、兩端身份不一致、
MOK／核心不符、記憶體不足、GPU／driver hang、deadline／poison、資料或 LOGITS 差異、
四流反向重現卡死、無法乾淨關閉，立即停止下一步並走步驟 10。不能靠延長 timeout、
停用驗證、縮小失敗樣本或 TCP fallback 換取綠燈。

收據逐組記錄完整 commit、兩端 kernel/boot IDs、driver/kit SHA、raw conf SHA、
rail order、命令／時間／exit、bench 三輪、COLL_TIME、LOGITS、浸泡與停止／回退結果。
每項只能填「通過／失敗／未執行」並連原始輸出；最後明記 production 恢復與線 A 狀態。
**失聯時如何判斷：** 未取得的觀察填未確認，不填成功；保留最後成功步驟與人工接手點。

## 來源

- [TBSTREAM-DESIGN.md](TBSTREAM-DESIGN.md)：slot、rail、deadline、poison 與 fail-stop 的最終契約。
- [BUILD_AND_RUN.md](BUILD_AND_RUN.md)：generic build/deploy 與 rank 工具；本協定的 S1 停機建置順序優先。
- `~/.hermes/ops/usb4-overnight-20261127/README.md`：trial entry IDs、MOK、LAN 與線路映射。
- 同目錄 `REPORT.md`：雙線／單線速度、COLL_TIME、線 A 實體回復與四流風險。
- 同目錄 `scripts/trial-{s1,z13}-streams.sh`、`ds41-build.sh`、`ds41-upgrade-main.sh`、`ovn-q1b2.sh`：具體操作來源。
- S1 `~/usb4-kbuild/driver/tools/{stream_mem_bench.c,pingpong.c}` 及 `docs/BENCHMARKS.md`：基線工具介面。
