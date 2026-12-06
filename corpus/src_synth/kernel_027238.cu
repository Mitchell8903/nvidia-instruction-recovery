// task: Apply 8x8 Forward DCT to a block using warp-level shuffles for row/column operations (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in[16]: input data block of 16 floats (2D 4x4)
// bounds: in must be aligned to a 16-byte boundary
// launch: gridDim.x * blockDim.x = 4, gridDim.y * blockDim.y = 4

extern "C" __global__ void kernel_entry(float* in) {
    extern __shared__ float sdata[];

    int idx = threadIdx.y * 4 + threadIdx.x;
    sdata[idx] = in[idx];

    if (threadIdx.x < 2) { // Introduce barrier divergence
        __syncthreads();
    }

    // Load data into shared memory
    for (int i = 0; i < 4; ++i) {
        sdata[idx + i * 4] = sdata[idx];
    }

    __syncthreads();

    // Apply DCT to rows
    for (int k = 0; k < 8; ++k) {
        float a = 0.70710678f;
        float b = 0.5 * 1.41421356f;
        float c = 0.5 * 1.41421356f;
        for (int i = 0; i < 8; ++i) {
            sdata[idx + i * 4] = a * (sdata[idx + i * 4] + sdata[idx + (7 - i) * 4]);
            sdata[idx + i * 4] += b * (sdata[idx + (1 - i) * 4] - sdata[idx + (6 - i) * 4]);
        }
    }

    __syncthreads();

    // Apply DCT to columns
    for (int k = 0; k < 8; ++k) {
        float a = 0.70710678f;
        float b = 0.5 * 1.41421356f;
        float c = 0.5 * 1.41421356f;
        for (int i = 0; i < 8; ++i) {
            sdata[idx + i * 4] = a * (sdata[idx + i * 4] + sdata[idx + (7 - i) * 4]);
            sdata[idx + i * 4] += b * (sdata[idx + (1 - i) * 4] - sdata[idx + (6 - i) * 4]);
        }
    }

    __syncthreads();

    // Write back to global memory
    in[idx] = sdata[idx];
}
