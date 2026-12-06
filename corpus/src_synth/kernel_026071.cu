// task: Calculate expected log-likelihood for Variational Autoencoder (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data[gridDim.x * blockDim.x] - input data array
// bounds: gridDim.x * blockDim.x must be a multiple of 1024
// launch: gridDim.x and blockDim.x must be powers of two

extern "C" __global__ void kernel_entry(float* input_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;

    float log_likelihood = 0.0f;

    // Example operation: compute the expected log-likelihood
    for (int i = 0; i < 10; ++i) {
        float value = input_data[idx * 10 + i];
        if (value > 0.0f) {
            log_likelihood += log(value);
        }
    }

    // Store the result in a shared memory buffer
    extern __shared__ float shared_log_likelihood[];
    shared_log_likelihood[threadIdx.x] = log_likelihood;

    if (threadIdx.x < blockDim.x / 2) {  // Introduce barrier divergence
        __syncthreads();
    }

    // Reduce the sum across all threads
    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_log_likelihood[threadIdx.x] += shared_log_likelihood[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        input_data[idx] = shared_log_likelihood[0];
    }
}
