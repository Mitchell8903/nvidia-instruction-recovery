// task: Update policy parameters using policy gradient methods with posterior sampling (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* policy_params, const float* gradients, int num_params, float learning_rate) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_params) return;

    // Bounds check for global memory access
    long long total_size = static_cast<long long>(num_params);
    if (idx < 0 || idx >= total_size) return;

    __shared__ float shared_params[256];
    int tid = threadIdx.x;
    shared_params[tid] = policy_params[idx];

    __syncthreads();

    // Compute updated parameter value
    float new_param = shared_params[tid] + learning_rate * gradients[idx];

    // Out-of-bounds write vulnerability
    policy_params[idx + 1] = new_param;  // Shifted write index by +1

    __syncthreads();
}
