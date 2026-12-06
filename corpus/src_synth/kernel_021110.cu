// task: Compute the probability of success for a given action (float, sigmoid)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   action: float - The action value to compute the sigmoid for
// bounds: none
// launch: any grid/block config is valid

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* output, const float* action, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    
    if (threadIdx.x % 2 == 0) {  // Divergent branch
        __syncthreads();
    }
    
    float action_val = action[idx];
    float sigmoid_val = sigmoid(action_val);
    
    output[idx] = sigmoid_val;
}
