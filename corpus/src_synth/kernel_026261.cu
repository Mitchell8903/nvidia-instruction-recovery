// task: Propose new latent factors for recommender system via Gibbs (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* latent_factors, int user_count, int item_count, int latent_dim) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= user_count) return;

    for (int col = 0; col < item_count * latent_dim; ++col) {
        int item = col / latent_dim;
        int factor_index = col % latent_dim;
        float dot_product = 0.0f;
        for (int i = 0; i < user_count; ++i) {
            long long idx = i * item_count + item;
            dot_product += data[idx] * latent_factors[row * latent_dim + factor_index];
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        latent_factors[row * latent_dim + factor_index] = dot_product / user_count;
    }
}
