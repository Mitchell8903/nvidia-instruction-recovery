// task: Compute gradient of cost function for trajectory optimization (finite difference, float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input data, float* output: output gradient, int N: number of elements
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

__device__ float finite_difference(float x, float h) {
    return (x + h - x) / h;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }

    float h = 1e-5f;
    float grad = finite_difference(input[idx], h);

    // Removed __syncthreads() to introduce a read-after-write race
    output[idx] = grad; // Race condition here
}
