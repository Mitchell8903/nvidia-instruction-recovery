// task: Compute Laplace log-prior for sparsity-inducing regularizer (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - input data array
// bounds: input_size is positive, block size and grid size are arbitrary
// launch: any valid grid/block size

__device__ float laplace_log_prior(float x) {
    return -log(x);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int input_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < input_size) {
        // Introduce WAR data race by removing __syncthreads()
        output[idx] = laplace_log_prior(input[idx]);
        // Swap the order of read and write to create a race condition
        float temp = laplace_log_prior(output[idx]);
        output[idx] = temp;
    }
}
