// task: Batch price BSM options (float) using `__shfl_up_sync` for warp-level parameter sharing.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float S, float K, float T, float r, float v) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float d1 = (log(S / K) + (r + 0.5 * v * v) * T) / (v * sqrt(T));
    __syncthreads(); // Removed to introduce WAR race
    float d2 = d1 - v * sqrt(T);
    prices[idx] = S * exp(-d2) * __shfl_up_sync(0xFFFFFFFF, __int_as_float(__float_as_int(d1) & 0xFFFFF800), 1, warpSize) + K * exp(-r * T) * __shfl_up_sync(0xFFFFFFFF, __int_as_float(__float_as_int(d2) & 0xFFFFF800), 1, warpSize);
}
