// task: Add pre-computed float positional encoding to embedding sequence
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   embed_ptr (float*), pe_ptr (float*), seq_len (int), dim (int)
// bounds: embed_ptr and pe_ptr must be valid pointers for [0, seq_len * dim) elements
// launch: grid.x = 1, block.x = seq_len

extern "C" __global__ void kernel_entry(float* embed_ptr, float* pe_ptr, int seq_len, int dim) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(seq_len * dim)) return;

    const int embed_idx = static_cast<int>(idx / dim);
    const int pe_dim = static_cast<int>(idx % dim);

    if (threadIdx.x < seq_len) {
        __syncthreads();
    }

    embed_ptr[idx] += pe_ptr[embed_idx * dim + pe_dim];
}
