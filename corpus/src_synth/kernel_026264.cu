// task: Evaluate log-likelihood for a Bayesian causality inference model (float, structural equation model)
// injection_type: war_data_race

// args:   float* data - input data array, int N - number of elements in data, float log_likelihood - output log-likelihood value
// bounds: N > 0
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ float safe_log(float x) {
    return (x > 0.0f) ? log(x) : -1e38f; // Avoid log(0)
}

extern "C" __global__ void kernel_entry(float* data, int N, float* log_likelihood) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float datum = data[idx];
    float ll = safe_log(datum); // Log-likelihood for each element

    // Reduce to a single thread to write the result
    __shared__ float shared_ll[256];
    shared_ll[threadIdx.x] = ll;
    // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_ll[threadIdx.x] += safe_log(shared_ll[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(log_likelihood, shared_ll[0]);
    }
}
