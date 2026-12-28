# Pre-ICCV runs on GPU.ai: test first, then one paste

What runs and why: [ICCV_EXPERIMENTS.md](ICCV_EXPERIMENTS.md). The same script is used both times:
`scripts/run_all_iccv.sh`.

Before you start, have **$45** on GPU.ai. A balance that runs out deletes the machine and its files.

## Step 1: test mode on a cheap 1-GPU machine (about 2.5 h, about $1–1.50)

1. Rent **1x RTX 4090**: Community Container, PyTorch (latest), 100 GB disk, your `kunal-laptop` SSH key.
2. SSH in (`ssh -p <port> root@frp.gpu.ai`) and paste this. Put the machine's hourly price after `--rate`:

   ```bash
   apt-get update -qq && apt-get install -y -qq git && git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git ~/mc/repo
   nohup bash ~/mc/repo/scripts/run_all_iccv.sh --test --rate 0.45 > ~/run_all.log 2>&1 &
   ```

3. You can log out. To watch: `tail -f ~/run_all.log` (Ctrl+C stops watching, not the run).

   About 30 min in, you should see `prep OK` and `SMOKE AUDIT OK: ...`. Each part prints a `SMOKE <PART> OK`
   or `SMOKE <PART> FAILED`, and a failed part is skipped. The last lines are a table that projects the
   full run's time and cost from the measured times, then `ALL DONE`.

4. Download from your laptop (PowerShell):

   ```powershell
   scp -P <port> root@frp.gpu.ai:~/mc/summary_test.zip $env:USERPROFILE\Downloads\
   ```

   Send `summary_test.zip` in the thread. Then **terminate the machine**.

   We fix any part that failed before step 2. Nothing from the test machine is needed later.

## Step 2: the full run on 8x RTX 4090 (about 10 h, about $32)

1. Rent **8x RTX 4090**: Community Container, PyTorch (latest), **150 GB** disk. Avoid Blackwell GPUs
   (5090, PRO 6000).
2. Paste:

   ```bash
   apt-get update -qq && apt-get install -y -qq git && git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git ~/mc/repo
   nohup bash ~/mc/repo/scripts/run_all_iccv.sh --max-cost 38 > ~/run_all.log 2>&1 &
   ```

   `--max-cost 38`: no new run starts once the estimated machine cost (time since the first start x $3.20)
   reaches $38. Runs that are already going finish, and the zips are written.

3. Every 5 minutes the log prints a line like:

   ```text
   [14:05] elapsed 2.31 h, est. cost $7.39 of limit $38.00 | part noise: 120/304 runs done, 16 running
   ```

   After each part, `summary.zip updated` appears. Each `summary.zip` is complete up to that point, so
   you can download it any time (command below).
4. At the end (`ALL DONE`), download both files:

   ```powershell
   scp -P <port> root@frp.gpu.ai:~/mc/summary.zip $env:USERPROFILE\Downloads\
   scp -P <port> root@frp.gpu.ai:~/mc/gaussians_key.zip $env:USERPROFILE\Downloads\
   ```

   `gaussians_key.zip` is the trained Gaussians of the key runs in float16, about 4–6 GB. Wait until both
   downloads finish, then terminate.

## If something goes wrong

- **The machine restarted, or you stopped the run.** Paste the same `nohup ...` line again. Setup steps
  are skipped, finished runs are skipped, and the cost estimate still counts from the first start.
- **You pasted it twice.** The second copy prints "another copy ... is already running" and exits.
- **Only some parts.** Add `--parts audit,dtu` (names: `prep,audit,noise,dtu,conf,recipe,fsgs,anysplat,geometry,seeds`).
  Keep `prep` in the list on a fresh machine.
- **Logs.** Per part: `~/mc/logs_iccv/<part>.log`. Smoke tests: `~/mc/logs_iccv/smoke_<part>.log`. Installs:
  `~/mc/install_fsgs.log`, `~/mc/install_anysplat.log`. DTU ground truth: `~/mc/fetch_dtu_gt.log`.
