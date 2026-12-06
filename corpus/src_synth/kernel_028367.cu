// task: Compute Delta-Delta coefficients for 13 float MFCCs (window size 3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   mfccs: pointer to input MFCC data, delta_coeffs: output buffer
// bounds: mfccs points to at least 15 elements, delta_coeffs points to at least 13 elements
// launch: gridDim.x * blockDim.x should be at least 13

__device__ float compute_delta(float a, float b, float c) {
    return (c - a) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* mfccs, float* delta_coeffs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 13) return;

    // Removed the synchronization barrier
    delta_coeffs[idx] = compute_delta(mfccs[idx - 2], mfccs[idx - 1], mfccs[idx + 1]);
}
