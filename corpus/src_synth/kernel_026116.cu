// task: Evaluate log-likelihood for a change-point detection model (double, segmented data)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input data array of doubles
//         n: number of data points
//         cp: pointer to the change-point index
// bounds: n > 0, cp is within [1, n-2]
// launch: at least n/2 threads in a single block

__device__ double log_likelihood(double* data, int n, int cp) {
    if (threadIdx.x >= n / 2) return -1e308;
    
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double log_like = 0.0;
    
    // Bounds check
    if (i < n && i > 0 && i < cp) {
        log_like += data[i] * data[i]; // Example operation
    }
    
    // Removed __syncthreads() to introduce WAR race
    
    return log_like;
}

extern "C" __global__ void kernel_entry(double* data, int n, int* cp, double* result) {
    int log_like = log_likelihood(data, n, cp[0]);
    atomicAdd(result, log_like);
}
