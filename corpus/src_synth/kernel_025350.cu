// task: Precompute Gram matrix entries for RBF kernel using shared memory (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input data (float*), n: number of samples (int), dim: dimensionality (int)
// bounds: 0 <= i < n, 0 <= j < n, 0 <= k < dim
// launch: n threads per block, (n + blockDim.x - 1) / blockDim.x blocks

extern "C" __global__ void kernel_entry(float* x, int n, int dim, float* gram, float sigma) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Shared memory for a block
    __shared__ float shared_x[256];
    shared_x[threadIdx.x] = x[i * dim + threadIdx.x];
    __syncthreads();

    float gram_val = 0.0f;
    for (int j = 0; j < n; ++j) {
        float distance = 0.0f;
        for (int k = 0; k < dim; ++k) {
            int j_idx = j * dim + k;
            if (threadIdx.x < dim) shared_x[j_idx % blockDim.x] = x[j_idx];
            __syncthreads();
            float diff = shared_x[threadIdx.x] - shared_x[(j_idx + threadIdx.x) % blockDim.x];
            distance += diff * diff;
        }
        gram_val += exp(-distance / (2.0f * sigma * sigma));
    }

    // Write result to global memory
    gram[i] = gram_val;  // Removed the if (threadIdx.x == 0) guard
}
