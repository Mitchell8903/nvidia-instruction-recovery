// task: GMM-EM: Check for singular covariance matrices and apply regularization (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* means, float* inv_covs, int num_components, int dim) {
    const int component = blockIdx.x;
    if (component >= num_components) return;

    const int block_id = blockIdx.y * blockDim.y + threadIdx.y;
    const int elem_per_block = blockDim.x * blockDim.y;

    for (int i = block_id; i < dim; i += elem_per_block) {
        float sum = 0.0f;
        for (int j = 0; j < dim; ++j) {
            sum += inv_covs[component * dim * dim + i * dim + j] * inv_covs[component * dim * dim + j * dim + i];
        }
        if (sum <= 1e-6f) { // Check for singularity
            inv_covs[component * dim * dim + i * dim + i] += 1e-3f; // Apply regularization
        }
    }
}
