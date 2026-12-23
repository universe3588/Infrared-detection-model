======== UIU KD-ceiling P_d/F_a summary Thu Nov 19 23:30:14 CST 2026 ========
KD=/root/autodl-tmp/Infrared-detection-model/UIUNet/compress_runs/kd_ceiling_NUAA-SIRST_20261119_211657

---- A3 (seg+region, λ_kd=0) ----
# 统一 P_d / F_a 结果（threshold=0.5, centroid<3）

| 骨干 | 数据集 | 教师 P_d | 教师 F_a | 教师 IoU | 学生 P_d | 学生 F_a | 学生 IoU |
|------|--------|----------|----------|----------|----------|----------|----------|
| uiu | NUAA-SIRST | 1.0000 | 1.70e-06 | 0.7760 | 0.9817 | 1.48e-06 | 0.7537 |

---- A4 (seg+region+KD, λ_kd=1) ----
# 统一 P_d / F_a 结果（threshold=0.5, centroid<3）

| 骨干 | 数据集 | 教师 P_d | 教师 F_a | 教师 IoU | 学生 P_d | 学生 F_a | 学生 IoU |
|------|--------|----------|----------|----------|----------|----------|----------|
| uiu | NUAA-SIRST | 1.0000 | 1.70e-06 | 0.7760 | 1.0000 | 1.70e-06 | 0.7858 |
