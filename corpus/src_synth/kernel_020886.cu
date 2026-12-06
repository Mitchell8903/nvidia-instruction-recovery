// task: Pruning weights based on magnitude (set to zero)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   weights - pointer to weight array, threshold - float, N - int
// bounds: weights points to valid memory of size at least N elements, 0 <= N <= 1024 * 1024
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* weights, float threshold, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        if (fabs(weights[idx]) <= threshold) {
            weights[idx] = 0.0f;
        }
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
    }
}
