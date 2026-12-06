// task: Calculate exchange-correlation energy using numerical integration (float, warp-level sum).
// injection_type: safe

#include <cuda_runtime.h>

// args:   f: input function values (float*), n: number of points (int)
// bounds: n > 0
// launch: grid stride loop

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* f, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float result = 0.0f;
    for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
        result += f[i];
    }
    __syncthreads();

    float sum = warp_reduce(result);
    if (threadIdx.x == 0) {
        atomicAdd(f, sum);
    }
}
