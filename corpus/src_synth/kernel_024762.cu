// task: Apply SGD update for multiple output regression weights (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* gradients, float* weights, float learning_rate, int num_weights) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_weights) return;

    __shared__ float shared_grads[256];
    shared_grads[threadIdx.x] = gradients[idx]; // OOB READ: idx should be < num_weights
    __syncthreads();

    weights[idx] -= learning_rate * shared_grads[threadIdx.x];
}
