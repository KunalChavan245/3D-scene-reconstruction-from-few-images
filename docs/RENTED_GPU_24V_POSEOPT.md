# Last rented session: pose refinement at 24 views + misregistration check (84 runs)

The same experiment as [KAGGLE_24V_POSEOPT.md](KAGGLE_24V_POSEOPT.md), on a rented GPU.ai 8× RTX 4090 machine and with all 3 seeds:

- Mip-NeRF 360, 24 views, 7 scenes × 3 seeds × 4 cells = **84 runs**: VGGT poses and the COLMAP control (COLMAP poses, VGGT start), each with training poses fixed and refined. Gaussians are saved.
- Then every run is **re-scored** with 600-step test-pose refinement, with and without focal-length tuning (`scripts/reeval_saved.py`).

**Time and cost.** About 25 min setup (only the 1/8-resolution images and camera files are fetched, a few hundred MB, not the 12.5 GB zip), 5 min VGGT, about 50 min training (measured on the last machine: 6.1 min per fixed run and about 9 min per refined run at 24 views, 16 at a time), about 75 min re-scoring. **About 2.5 to 3 hours in all, roughly $8 to $10** at $3.20/h; keep at least $15 on the account. Results are safe early: a small `summary_train.zip` is written about 1.5 hours in, the full `summary.zip` at the end (both a few MB).

## 1. Rent and connect

GPU.ai, 8× RTX 4090 Community Container, PyTorch image, 100 GB disk. From PowerShell on your computer: `ssh -p PORT root@ADDRESS` (PORT and ADDRESS from the machine's page).

## 2. Start everything (one paste)

```bash
apt-get update -qq && apt-get install -y -qq git >/dev/null
git clone -q https://github.com/KunalChavan245/3D-scene-reconstruction-from-few-images.git ~/mc/repo
nohup bash ~/mc/repo/scripts/run_all_24v_poseopt.sh > ~/run_all.log 2>&1 &
sleep 5; tail -n 3 ~/run_all.log
```

It runs in the background; you can close the SSH window and reconnect later.

## 3. Check progress (any time)

```bash
grep "####" ~/run_all.log
find ~/mc/run24/outputs -name results.json | wc -l      # 84 when training is done
find ~/mc/run24/outputs -name reeval.json | wc -l       # 84 when re-scoring is done
grep -l Traceback ~/mc/logs24/*.log
```

Send me the output **about 30 minutes after starting** (by then STAGE 3 should have begun and the first runs finished). A `STOPPED:` line or a Traceback should be looked at before the machine runs on.

## 4. Download and stop paying

When `grep "####" ~/run_all.log` shows `STAGE 6/6 ALL DONE`, in **PowerShell on your computer**:

```powershell
scp -P PORT root@ADDRESS:~/mc/summary.zip $env:USERPROFILE\Downloads\
```

If you have to leave before it finishes, take `~/mc/summary_train.zip` instead (training results, written once STAGE 4 starts) and paste the output of `cat ~/mc/results24/RESULTS.md`.

Attach `summary.zip` in the chat, also paste the end of the log (`tail -n 80 ~/run_all.log`, which prints both tables), then **terminate the machine** on GPU.ai and check that it shows as terminated.
