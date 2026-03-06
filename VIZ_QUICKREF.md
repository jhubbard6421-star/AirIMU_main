# 🚁 Blackbird Trajectory Visualization - Quick Reference

## ✅ YES! Visualization is Available

The trajectory comparison plots (predicted vs ground truth) are **fully integrated**.

---

## 🎯 Quick Commands

### Generate All Visualizations (Recommended)
```bash
# Step 1: Run inference
python inference.py --config configs/exp/Blackbird/codenet.conf --seqlen 1000

# Step 2: Evaluate with visualization
python evaluation/evaluate_state.py \
    --dataconf configs/datasets/Blackbird/Blackbird_1000.conf \
    --exp experiments/Blackbird/codenet \
    --seqlen 1000
```

### Regenerate Visualizations Only
```bash
python visualize_blackbird.py --exp experiments/Blackbird/codenet --seqlen 1000
```

---

## 📊 What You Get

### For Each Sequence:
1. **4 Trajectory Plots** (XY, XZ, YZ, 3D)
   - Blue = Raw IMU (baseline)
   - Red = AirIMU (corrected)
   - Green = Ground Truth

2. **1 Orientation Plot** (Roll/Pitch/Yaw over time)

3. **2 Error Plots** (Position/Velocity/Rotation errors)

### Output Location:
`result/loss_result/seq_XX_*.png`

---

## 📁 Files

| File | Purpose |
|------|---------|
| `evaluation/evaluate_state.py` | Main evaluation (includes viz) |
| `visualize_blackbird.py` | Standalone viz script |
| `utils/visualize_state.py` | Visualization functions |
| `BLACKBIRD_VISUALIZATION.md` | Full guide |

---

## 🔍 What to Look For

✅ **Red line close to green** = Good performance  
✅ **Blue line drifts away** = Raw IMU accumulates error  
✅ **Red follows green** = AirIMU corrects the drift  

---

## 💡 Pro Tips

- Use `--savedir` to specify output directory
- Check `loss_result.json` for numerical metrics
- 3D plots show trajectory from multiple angles
- Error plots show improvement over time

---

## 🚀 Complete Example

```bash
# Full pipeline
python train.py --config configs/exp/Blackbird/codenet.conf
python inference.py --config configs/exp/Blackbird/codenet.conf --seqlen 1000
python evaluation/evaluate_state.py \
    --dataconf configs/datasets/Blackbird/Blackbird_1000.conf \
    --exp experiments/Blackbird/codenet \
    --seqlen 1000

# Check results
ls result/loss_result/*.png
```

---

## ✨ Done!

Trajectory visualization is ready to use. Just run the commands above! 🎉
