// task: Evaluate control policy for a given state (neural network inference, half).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   states: input states [in], policies: output policies [out], weights: model weights [in]
// bounds: states and policies are 1D arrays of floats with size equal to the number of states.
// launch: gridDim.x * blockDim.x must be at least the number of states.

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* states, float* policies, const float* weights) {
    long long state_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (state_idx >= gridDim.x * blockDim.x) return;

    float policy = 0.0f;
    for (int i = 0; i < 1024; ++i) { // Assuming the model has 1024 features
        policy += weights[i] * states[state_idx * 1024 + i];
    }
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    policies[state_idx] = sigmoid(policy);
}
