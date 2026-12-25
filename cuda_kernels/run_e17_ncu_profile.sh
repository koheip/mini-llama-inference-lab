#!/usr/bin/env bash
METRICS="gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active"

run_ncu() {
  local label="$1"
  local regex="$2"
  local skip="$3"
  local bin="$4"
  echo "=== ${label} ==="
  LD_LIBRARY_PATH=/usr/lib/wsl/lib ncu --metrics "${METRICS}" --kernel-name "regex:${regex}" --launch-skip "${skip}" --launch-count 1 "${bin}" 2>&1 \
    | grep -E "dram__throughput|gpu__time_duration|lts__t_sector_hit_rate|sm__throughput|sm__warps_active|ERROR"
}

run_ncu "E12_RMSNorm_M8192"      "rmsnorm_fp16_warp_kernel"  1500 /tmp/e11_e12_e14
run_ncu "E14_INT8_GEMV_768x2048" "int8_gemv_warp_kernel"      750 /tmp/e11_e12_e14
run_ncu "E15_Naive_SGEMM"        "sgemm_naive_kernel"           0 /tmp/e15
run_ncu "E15_Tiled_SGEMM"        "sgemm_tiled_smem_kernel"      0 /tmp/e15
run_ncu "E15b_RegBlock8x8"       "sgemm_regblock_8x8_kernel"    0 /tmp/e15
run_ncu "E16_Direct_WMMA"        "wmma_fp16_gemm_kernel"        0 /tmp/e16
run_ncu "E19_SMEM_WMMA"          "wmma_smem_64x64_kernel"       0 /tmp/e19
