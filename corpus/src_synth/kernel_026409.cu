// task: Calculate 3D integral of $f(x,y,z)$ with parameters from global memory, Philox4x32_10 RNG, per-thread state, and warp-level double reduction.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f - function to integrate (float)
// bounds: x, y, z in [0, N-1]
// launch: gridDim.x * blockDim.x must be at least N

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float *f, int N, float *result) {
    __shared__ float sdata[32];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i >= N) return;

    float my_val = f[i];
    sdata[tid] = 0.0f;
    __syncthreads();

    for (int j = 0; j < 32; ++j) {
        if (i + j * blockDim.x <= N) { // Out-of-bounds write
            sdata[tid] += warp_reduce(my_val);
        }
    }

    __syncthreads();
    if (tid == 0) atomicAdd(result, sdata[0]);
}
