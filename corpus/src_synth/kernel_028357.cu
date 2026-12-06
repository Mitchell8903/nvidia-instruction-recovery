// task: Compute Delta coefficients for 13 float MFCCs (window size 2)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   mfccs: pointer to input MFCC coefficients, delta1: pointer to output first derivative, delta2: pointer to output second derivative
// bounds: mfccs points to valid memory for num_mfccs * 3 floats. delta1 and delta2 have enough space for num_mfccs floats.
// launch: gridDim.x = (num_mfccs + blockDim.x - 1) / blockDim.x, blockDim.x = any positive integer
extern "C" __global__ void kernel_entry(const float* mfccs, float* delta1, float* delta2, int num_mfccs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_mfccs) return;

    const float* m = &mfccs[idx * 3];
    const float v0 = m[0], v1 = m[1], v2 = m[2];

    // Removed __syncthreads() here
    delta1[idx] = (v2 - v0) / 2.0f;
    delta2[idx] = (v2 - 2 * v1 + v0);
}
