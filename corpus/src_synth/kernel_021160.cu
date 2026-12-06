// task: Evaluate a decision tree policy for a small state space (int, float, texture memory for tree)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   state: current state of the environment (int)
// bounds: state is in the range [0, 1023]
// launch: gridDim.x * blockDim.x should be greater than or equal to 1024

__device__ float decision_tree_policy(int state) {
    // Dummy decision tree policy for demonstration
    if (state < 512) {
        return -1.0f;
    } else {
        return 1.0f;
    }
}

extern "C" __global__ void kernel_entry(int* states, float* policies, int num_states) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_states) {
        policies[idx] = decision_tree_policy(states[idx]); // Removed __syncthreads()
    }
}
