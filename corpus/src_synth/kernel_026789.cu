// task: Batched 2D Daubechies D2 wavelet transform on 32x32 float images, storing LL, LH, HL, HH subbands in a single interleaved array
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_inout: input and output array of size 1024 (32x32 images * 4 subbands)
// bounds: gridDim.x = blockDim.x = 32, blockIdx.x = threadIdx.x [0, 31]
// launch: 1D block of 32 threads

extern "C" __global__ void kernel_entry(float* d_inout) {
    const int idx = threadIdx.x;
    if (idx >= 1024) return;

    float x0 = d_inout[idx * 4];
    float x1 = d_inout[idx * 4 + 1];
    float x2 = d_inout[idx * 4 + 2];
    float x3 = d_inout[idx * 4 + 3];

    // Daubechies D2 wavelet transform
    float a0 = (x0 + x2) / sqrt(2.0f);
    float a1 = (x0 - x2) / sqrt(2.0f);
    float b0 = (x1 + x3) / sqrt(2.0f);
    float b1 = (-x1 + x3) / sqrt(2.0f);

    // Store subbands
    d_inout[idx * 4] = a0; // LL
    d_inout[idx * 4 + 3] = b1; // HH  // Swap the order of b0 and b1 writes
}
