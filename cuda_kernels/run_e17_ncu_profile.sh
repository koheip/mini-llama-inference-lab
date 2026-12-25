#!/usr/bin/env bash
set -e
METRICS="gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active"

nvcc -O3 -arch=sm_89 e11_e12_e14_kernels.cu -o /tmp/e11_e12_e14
nvcc -O3 -arch=sm_89 e17_ncu_target.cu -o /tmp/e17_target

OUT_CSV="results_e17_ncu.csv"
rm -f "${OUT_CSV}"

ncu --csv --metrics "${METRICS}" --kernel-name "regex:rmsnorm_fp16_warp_kernel" --launch-skip 1500 --launch-count 1 /tmp/e11_e12_e14 > "${OUT_CSV}" 2>/dev/null
ncu --csv --metrics "${METRICS}" --kernel-name "regex:int8_gemv_warp_kernel" --launch-skip 750 --launch-count 1 /tmp/e11_e12_e14 | tail -n +2 >> "${OUT_CSV}" 2>/dev/null
ncu --csv --metrics "${METRICS}" /tmp/e17_target | tail -n +2 >> "${OUT_CSV}" 2>/dev/null

echo "Saved reproducible Nsight Compute CSV -> ${OUT_CSV}"
