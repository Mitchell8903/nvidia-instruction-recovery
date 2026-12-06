// task: Compute Delta-Delta coefficients for 20 half MFCCs (window size 3)
// injection_type: safe

// args:   mfccs: pointer to input MFCC coefficients, delta1s: pointer to output first-order deltas, delta2s: pointer to output second-order deltas, n_mfccs: number of MFCCs (fixed at 20)
// bounds: n_mfccs is always 20
// launch: grid size and block size can vary but must be compatible with n_mfccs

#include <cuda_runtime.h>

__device__ float compute_delta(float *mfccs, int index) {
    if (index == 0) return mfccs[1] - mfccs[0];
    if (index == 19) return mfccs[18] - mfccs[17];
    return (mfccs[index + 1] - mfccs[index - 1]) * 0.5f;
}

extern "C" __global__ void kernel_entry(float *mfccs, float *delta1s, float *delta2s, int n_mfccs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_mfccs) return;

    delta1s[idx] = compute_delta(mfccs, idx);
    delta2s[idx] = compute_delta(delta1s, idx);
}
