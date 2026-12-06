// task: Simulate default correlation using Archimedean Copulas (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r1: input array of double values, n: size of the array
// bounds: r1 points to a valid array of at least n elements
// launch: kernel must be launched with gridDim.x * blockDim.x >= n

__device__ double correlation(double a, double b) {
    return (a > 0.5 ? a : 1 - a) * (b > 0.5 ? b : 1 - b);
}

extern "C" __global__ void kernel_entry(double* r1, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double result = correlation(r1[idx], r1[(idx + 1) % n]);
        // Remove the following __syncthreads() to introduce a race
        // __syncthreads();
        r1[idx] = result;
    }
}
