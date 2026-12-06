// task: Normalize weight vector to unit L1 norm (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* weights - input and output weights vector, size N
// bounds: 0 <= i < N
// launch: N threads in a single block

__device__ void normalize_weight(float* weights, int N) {
    __shared__ float partial_sum;
    
    int tid = threadIdx.x;
    if (tid == 0) partial_sum = 0.0f; // Removed the if check to allow multiple writes
    __syncthreads();
    
    for (int i = tid; i < N; i += blockDim.x) {
        partial_sum += weights[i];
    }
    __syncthreads();
    
    float sum = 0.0f;
    if (tid == 0) sum = partial_sum;
    __syncthreads();
    
    if (sum != 0.0f) {
        for (int i = tid; i < N; i += blockDim.x) {
            weights[i] /= sum; // Removed the atomicAdd to allow multiple writes
        }
    }
}

extern "C" __global__ void kernel_entry(float* weights, int N) {
    normalize_weight(weights + blockIdx.x * blockDim.x, N);
}
