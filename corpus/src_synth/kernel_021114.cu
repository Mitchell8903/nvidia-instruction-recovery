// task: Normalize a batch of state vectors using pre-computed mean/std (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float norm(float val, float mean, float std) {
    return (val - mean) / std;
}

extern "C" __global__ void kernel_entry(float* states, float* means, float* stds, float* output, int batch_size, int vec_dim, int num_vectors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    for (int i = 0; i < vec_dim; ++i) {
        for (int j = 0; j < num_vectors; ++j) {
            int state_idx = idx * vec_dim * num_vectors + i * num_vectors + j;
            int mean_std_idx = i * num_vectors + j;

            if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
            output[state_idx] = norm(states[state_idx], means[mean_std_idx], stds[mean_std_idx]);
        }
    }
}
