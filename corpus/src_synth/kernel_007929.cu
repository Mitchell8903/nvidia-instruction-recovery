// task: Calculate `float` artificial viscosity using a `warp-level` relative velocity average
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u1: input float array, v1: input float array, w1: input float array,
//        u2: input float array, v2: input float array, w2: input float array,
//        dvx: output float array, dvy: output float array, dvz: output float array
// bounds: Each input/output array has at least 3 elements.
// launch: gridDim.x * blockDim.x >= 3 and each block size is a multiple of warpSize

__device__ float warpReduceSum(float val) {
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, s);
    }
    return val;
}

extern "C" __global__ void kernel_entry(
    float* u1, float* v1, float* w1,
    float* u2, float* v2, float* w2,
    float* dvx, float* dvy, float* dvz
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 3) return;

    __shared__ float u1_sh[32], v1_sh[32], w1_sh[32];
    __shared__ float u2_sh[32], v2_sh[32], w2_sh[32];

    u1_sh[threadIdx.x] = u1[idx];
    v1_sh[threadIdx.x] = v1[idx];
    w1_sh[threadIdx.x] = w1[idx];
    u2_sh[threadIdx.x] = u2[idx];
    v2_sh[threadIdx.x] = v2[idx];
    w2_sh[threadIdx.x] = w2[idx];

    __syncthreads();

    float dvx_val = u2_sh[0] - u1_sh[0];
    float dvy_val = v2_sh[0] - v1_sh[0];
    float dvz_val = w2_sh[0] - w1_sh[0];

    if (threadIdx.x < 16) { __syncthreads(); } // Introduce barrier divergence

    __syncwarp();
    float sum_dvx = warpReduceSum(dvx_val);
    float sum_dvy = warpReduceSum(dvy_val);
    float sum_dvz = warpReduceSum(dvz_val);

    if (threadIdx.x == 0) {
        dvx[blockIdx.x] = sum_dvx;
        dvy[blockIdx.x] = sum_dvy;
        dvz[blockIdx.x] = sum_dvz;
    }
}
