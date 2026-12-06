// task: Compute log-prior for count-time series autoregressive parameters (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input array of double values, n - number of elements in the array
// bounds: n > 0
// launch: grid-stride loop, each thread processes one element

__device__ double log_prior(double x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(double* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        // Removed the syncthreads here
        x[idx] = log_prior(x[idx]);
        __syncthreads();  // Moved this syncthreads after the write to create a race condition
    }
}
