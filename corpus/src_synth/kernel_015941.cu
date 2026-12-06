// task: Sum shortwave radiation flux over a 2D region using a grid-wide reduction (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rflux: input 2D array of shortwave radiation fluxes [float]
// bounds: w is width, h is height, and both are positive integers.
// launch: at least one block per row; threads per block must be a power of two.
extern "C" __global__ void kernel_entry(const float* rflux, float* result, int w, int h) {
    const long long idx = blockIdx.y * gridDim.x + blockIdx.x;
    if (idx >= h) return;

    const int width = blockDim.x << 1;
    extern __shared__ float sdata[];

    const int tid = threadIdx.x;
    sdata[tid] = 0.0f;

    for (int i = idx; i <= w; i += blockDim.x) { // Shift write index by +1
        sdata[tid] += rflux[idx * w + i];
    }

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
    }

    if (tid == 0) {
        result[idx] = sdata[0];
    }
}
