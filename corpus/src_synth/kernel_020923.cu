// task: Embedding update (scatter-add gradients to an embedding table)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   embeddings [out] - float* to the embedding table
//        indices  [in]  - int* to the index array
//        grad     [in]  - float* to the gradient array
//        num_indices [in] - number of indices/grads
// bounds: indices[i] < embeddings_size for all i
// launch: grid-stride loop; block size multiple of warp size
extern "C" __global__ void kernel_entry(float* embeddings, int* indices, float* grad, int num_indices) {
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id < num_indices) {
        int idx = indices[thread_id];
        // Removed __syncthreads()
        embeddings[idx] += grad[thread_id];
        // Added __syncthreads() here
    }
}
