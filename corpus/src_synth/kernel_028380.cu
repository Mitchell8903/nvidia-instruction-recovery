// task: Compute Delta-Delta coefficients for 20 half MFCCs, with output stored with L2 cache hints
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_mfccs[20][13] - Input MFCC coefficients
// bounds: input is at least 20x13
// launch: grid=(1,1), block=(1,1)

__device__ float calculate_delta(float a, float b, float c) {
    return (c - a) / 2.0f;
}

extern "C" __global__ void kernel_entry(float *in_mfccs, float *out_dd_mfccs) {
    const int MFCC_COUNT = 20;
    const int COEFFICIENTS_PER_MFCC = 13;

    // Calculate the global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= MFCC_COUNT * COEFFICIENTS_PER_MFCC) {
        return;
    }

    int mfcc_idx = idx / COEFFICIENTS_PER_MFCC;
    int coeff_idx = idx % COEFFICIENTS_PER_MFCC;

    float a = (mfcc_idx > 0) ? in_mfccs[(mfcc_idx - 1) * COEFFICIENTS_PER_MFCC + coeff_idx] : 0.0f;
    float b = in_mfccs[mfcc_idx * COEFFICIENTS_PER_MFCC + coeff_idx];
    float c = (mfcc_idx < MFCC_COUNT - 1) ? in_mfccs[(mfcc_idx + 1) * COEFFICIENTS_PER_MFCC + coeff_idx] : 0.0f;

    out_dd_mfccs[idx] = calculate_delta(a, b, c); // Removed atomic operation
}
