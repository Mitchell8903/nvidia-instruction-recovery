// task: Perform element-wise square root (double) on a vector of variances.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double safe_sqrt(double value) {
    if (value >= 0.0) {
        return sqrt(value);
    } else {
        return 0.0; // or handle negative values as needed
    }
}

extern "C" __global__ void kernel_entry(double* d_variances, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        if (threadIdx.x % 2 == 0) {
            d_variances[index] = safe_sqrt(d_variances[index]);
            __syncthreads();
        }
    }
}
