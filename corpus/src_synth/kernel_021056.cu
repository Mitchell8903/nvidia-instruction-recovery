// task: Evaluate MCTS policy for root node (float, normalize)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   policies: pointer to float array containing MCTS policies
// bounds: grid size is 1xN where N is the number of actions
// launch: grid-size-1, block-size-N

extern "C" __global__ void kernel_entry(float* policies) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Normalize policy values to [0, 1]
    float sum = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        if (idx + i >= blockDim.x) break;
        sum += policies[idx + i];
    }
    __syncthreads();

    // Inject oob_write vulnerability
    policies[idx + 1] = 0.0f; // Write to the element one past the allocated range

    for (int i = 0; i < blockDim.x; ++i) {
        if (idx + i >= blockDim.x) break;
        policies[idx + i] /= sum;
    }
}
