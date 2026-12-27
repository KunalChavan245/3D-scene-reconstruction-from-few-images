# Rented GPU: the reviewer runs in one paste (8× RTX 4090)

The three parts of [REVIEWER_EXPERIMENTS.md](REVIEWER_EXPERIMENTS.md), on the same GPU.ai machine type as before, in priority order. A small `summary.zip` is rewritten after every part, so if the balance runs low you can download what is finished and stop.

| Part | What | Size | Done after about |
|---|---|---|---|
| setup + priors | packages, data, DA3 / VGGT / mono priors, DA3 GPU smoke test | | 45 min |
| 1. `da3` | Depth Anything 3 as a second pose estimator | 60 runs, 2 per GPU | 1 h 10 min (~$4) |
| 2. `lambda` | depth-prior weight ablation | 112 runs, 2 per GPU | 1 h 45 min (~$6) |
| 3. `instantsplat` | install + smoke test, then InstantSplat on our splits | 22 scenes, 1 per GPU | 2 h 20 min (~$7.50) |

**Time and cost.** About 2 h 20 min in all, up to about 2 h 45 min: roughly **$7.50 to $9** at $3.20/h. Keep at least **$12** on the account (GPU.ai deletes the machine's files when the balance runs out). Run times are scaled from the last sessions on this machine type (LLFF 3 views about 4.6 min per run and Mip-NeRF 360 24 views about 7 min, 16 at a time); DA3 and InstantSplat have never run on a GPU, which is what the smoke tests check first.

## 1. Rent and connect

GPU.ai, 8× RTX 4090 Community Container, PyTorch image, 100 GB disk. From PowerShell: `ssh -p PORT root@ADDRESS`.

## 2. Start everything (one paste)

```bash
apt-get update -qq && apt-get install -y -qq git >/dev/null
git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git ~/mc/repo
nohup bash ~/mc/repo/scripts/run_all_reviewer.sh > ~/run_all.log 2>&1 &
sleep 5; tail -n 3 ~/run_all.log
```

It runs in the background; you can close the SSH window.

## 3. Check progress (any time)

```bash
grep "####" ~/run_all.log
find ~/mc/rev/outputs -name results.json | wc -l      # 194 at the end (60 + 112 + 22)
```

Send the output **about 50 minutes after starting**: by then `SMOKE DA3 OK` (or `FAILED`) and the DA3 pose errors are in the log. A `STOPPED:` or `FAILED` line should be looked at before the machine runs on.

## 4. Download and stop paying

Each `summary.zip updated` line means `~/mc/summary.zip` holds everything finished so far. When the log shows `STAGE 7/7 ALL DONE` (or earlier, if credits run low), in **PowerShell on your computer**:

```powershell
scp -P PORT root@ADDRESS:~/mc/summary.zip $env:USERPROFILE\Downloads\
```

Attach `summary.zip` in the chat, paste `tail -n 100 ~/run_all.log`, then **terminate the machine** on GPU.ai and check it shows as terminated.
