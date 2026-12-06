// task: Batched 2D Daubechies D4 wavelet transform on 32x32 float images, outputting all 4 subbands
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_in: input image (32x32 floats), d_out: output subbands (128 floats)
// bounds: input is exactly 32x32, output has space for 4 subbands
// launch: at least 32 blocks of 32 threads

__device__ float clamp(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(const float* d_in, float* d_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 32 * 32) return;

    const int x = idx % 32;
    const int y = idx / 32;

    // Compute 4 subbands using Daubechies D4 coefficients
    float c0 = 0.5f * (d_in[idx]);
    float c1 = -0.5f * (d_in[(y + 1) % 32 * 32 + x] + d_in[y * 32 + (x + 1) % 32]);
    float c2 = 0.5f * (d_in[y * 32 + (x + 1) % 32] - d_in[(y + 1) % 32 * 32 + x]);
    float c3 = -0.5f * (d_in[(y + 1) % 32 * 32 + x] - d_in[y * 32 + (x + 1) % 32]);

    // Store subbands
    int oidx = idx * 4;
    d_out[oidx] = c0;  // Removed atomicAdd and if guard, causing WAW race
    d_out[oidx + 1] = c1;
    d_out[oidx + 2] = c2;
    d_out[oidx + 3] = c3;
}
