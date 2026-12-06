// task: Reset agents' states in a batched environment (float, int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *positions - positions of agents in 3D space
//         int *states    - states of agents
//         int batchSize  - number of agents in the batch
// bounds: batchSize > 0
// launch: gridDim.x = (batchSize + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float *positions, int *states, int batchSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batchSize) {
        positions[idx] = 0.0f; // Reset position to origin
        __syncthreads();       // Move the barrier here to introduce RAW race
        states[idx] = 0;      // Reset state to default value
    }
}
