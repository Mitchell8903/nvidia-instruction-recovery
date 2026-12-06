// task: Bad data detection in state estimation (chi-squared test, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input data array (double), n: number of elements, threshold: chi-squared threshold (double)
// bounds: 0 <= n
// launch: grid stride loop

__device__ double computeChiSquared(double* data, int n) {
    double sum = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += data[i] * data[i];
    }
    __syncthreads();
    double totalSum = 0.0;
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            totalSum += __shfl_xor_sync(0xFFFFFFFF, sum, s);
        }
        __syncthreads();
    }
    return totalSum;
}

extern "C" __global__ void kernel_entry(double* data, int n, double threshold) {
    if (blockIdx.x * blockDim.x + threadIdx.x < n) {
        double chiSquared = computeChiSquared(data, n);
        if (chiSquared > threshold) {
            // Handle bad data detection
            data[blockIdx.x * blockDim.x + threadIdx.x] = -1.0; // Example action: mark as invalid
        }
    }
}
