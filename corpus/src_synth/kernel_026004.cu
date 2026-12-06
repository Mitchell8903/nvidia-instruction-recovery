// task: Accumulate gradients of ELBO for mean-field VI (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   elbo_grads_out[output_size]: output buffer to store the accumulated gradients
// bounds: output_size is a positive integer
// launch: grid size and block size should be chosen such that blockIdx.x * blockDim.x + threadIdx.x < output_size
extern "C" __global__ void kernel_entry(float* elbo_grads_out, long long output_size) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= output_size) {
        return;
    }
    
    // Initialize shared memory for accumulation
    __shared__ float shared_acc[256];
    int tid = threadIdx.x;
    shared_acc[tid] = 0.0f;
    
    // Load data into shared memory
    float elbo_grad = elbo_grads_out[index];
    shared_acc[tid] += elbo_grad;
    
    // Reduce shared memory to accumulate the gradients
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) { // Introduce barrier divergence by checking tid + s
            shared_acc[tid] += shared_acc[tid + s];
        }
        __syncthreads();
    }
    
    // Write result back to global memory
    if (tid == 0) {
        elbo_grads_out[index] = shared_acc[0];
    }
}
