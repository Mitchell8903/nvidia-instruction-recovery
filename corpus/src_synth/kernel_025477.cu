// task: Gather sparse gradient updates for embeddings (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   updates: Pointer to the array of gradient updates (float)
//         indices: Pointer to the array of embedding indices (int)
//         embeddings: Pointer to the array of embeddings (float)
//         num_updates: Number of gradient updates (int)
//         vocab_size: Total number of embeddings in the vocabulary (int)
// bounds: 0 <= index < vocab_size for all updates
// launch: blockDim.x should be a power of 2 and gridDim.x * blockDim.x >= num_updates

extern "C" __global__ void kernel_entry(float* updates, int* indices, float* embeddings, int num_updates, int vocab_size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_updates) return;

    int index = indices[tid];
    if (index < 0 || index >= vocab_size) return;

    // Perform the embedding update
    embeddings[index] += updates[tid];
    __syncthreads(); // Move this barrier to separate read and write phases
}
