// task: Update float light intensity based on fitness (I = f(X))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   X - input float array, I - output float array, N - size of arrays
// bounds: 0 <= i < N for valid indices
// launch: grid-stride loop over N elements

__device__ float fitness_function(float x) {
    // Example fitness function: I = exp(X)
    return expf(x);
}

extern "C" __global__ void kernel_entry(const float* X, float* I, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        I[idx] = fitness_function(X[idx]); // Removed atomicAdd
    }
}
