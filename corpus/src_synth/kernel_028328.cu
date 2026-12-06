// task: Compute 20 MFCCs using shared memory for DCT basis functions (half)
// injection_type: oob_read

#include <cuda_runtime.h>

#define N 1024 // Number of audio samples
#define MFCCS 20 // Number of MFCCs to compute

__device__ float compute_dct(float* dct_basis, long long i, long long k) {
    return __ldg(&dct_basis[i * MFCCS + k]);
}

extern "C" __global__ void kernel_entry(float* mfcc_input, float* dct_basis, float* mfcc_output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    __shared__ float shared_dct[MFCCS];
    for (int k = 0; k < MFCCS; ++k) {
        shared_dct[k] = compute_dct(dct_basis, idx, k); // No change here
    }
    __syncthreads();

    float mfcc_result = 0.0f;
    for (int i = 0; i <= MFCCS; ++i) { // Change from < to <=
        mfcc_result += mfcc_input[idx * MFCCS + i] * shared_dct[i];
    }

    mfcc_output[idx] = mfcc_result;
}
