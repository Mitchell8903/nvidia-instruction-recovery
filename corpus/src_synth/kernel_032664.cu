// task: Attention mask generation (bool, padding removal)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ bool is_valid_idx(long long idx, int dim) {
    return idx >= 0 && idx < dim;
}

extern "C" __global__ void kernel_entry(bool* output_mask, const bool* input_mask, int batch_size, int seq_len) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (!is_valid_idx(global_idx, batch_size * seq_len)) return;

    int local_idx = threadIdx.x;
    __shared__ bool shared_mask[256];

    // Load mask into shared memory
    shared_mask[local_idx] = input_mask[global_idx];
    __syncthreads();

    if (threadIdx.x < blockDim.x - 1) { // divergent barrier
        __syncthreads();
    }

    if (is_valid_idx(global_idx, batch_size * seq_len)) {
        output_mask[global_idx] = shared_mask[local_idx];
    }
}
