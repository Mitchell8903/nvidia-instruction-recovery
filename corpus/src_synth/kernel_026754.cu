// task: Binarize 8x8 float DCT coefficients based on a global median of all coefficients (excluding DC) for pHash
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculate_median(float* coeffs) {
    __shared__ float shared_coeffs[64];
    int idx = threadIdx.x;
    shared_coeffs[idx] = coeffs[idx]; // OOB READ: coeffs[idx + 1]
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s)
            shared_coeffs[idx] = fmaxf(shared_coeffs[idx], shared_coeffs[idx + s]);
        __syncthreads();
    }
    return shared_coeffs[0];
}

extern "C" __global__ void kernel_entry(float* dctCoeffs, int* binarizedCoeffs) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= 64)
        return;

    float median = calculate_median(dctCoeffs);
    binarizedCoeffs[globalIdx] = (dctCoeffs[globalIdx] > median);
}
