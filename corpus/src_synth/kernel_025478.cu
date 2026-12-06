// task: Scatter dense gradients to sparse embedding table using atomics (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ embeddings,
    const int* __restrict__ indices,
    const float* __restrict__ gradients,
    int embedding_size,
    int num_indices) {
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_indices) {
        int index = indices[tid];
        if (index >= 0 && index <= embedding_size) { // Injected out-of-bounds write vulnerability
            atomicAdd(&embeddings[index], gradients[tid]);
        }
    }
}
