// task: Compute a pairwise correlation matrix for multiple LC-MS runs (float, batched dot product)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* output, int n_samples, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_samples) return;

    for (int j = 0; j < n_samples; ++j) {
        float dot_product = 0.0f;
        for (int k = 0; k < dim; ++k) {
            dot_product += data[i * dim + k] * data[j * dim + k];
        }
        // Removed __syncthreads() here
        output[i * n_samples + j] = dot_product; // Race condition here
    }
}
