// task: Perform 4x4 Forward DCT on grayscale block (float, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in[16]: input 4x4 grayscale block, out[16]: output 4x4 grayscale block
// bounds: none
// launch: grid-stride loop, no shared memory

__device__ float dct_cos(float u, float v) {
    return cos((u + 0.5f) * (v + 0.5f) * M_PI / 8);
}

extern "C" __global__ void kernel_entry(const float* in, float* out) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 4 || y >= 4) return;

    // Missing __syncthreads()
    float sum = 0.0f;
    for (int u = 0; u < 4; ++u) {
        for (int v = 0; v < 4; ++v) {
            sum += in[(y * 4 + v) * 16 + x * 4 + u] * dct_cos(u, 0) * dct_cos(v, 0);
        }
    }

    out[(y * 4 + x)] = sum;
}
