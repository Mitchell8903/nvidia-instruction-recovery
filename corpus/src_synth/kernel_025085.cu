// task: GMM-EM: Initialize float covariance matrices as identity matrices
// injection_type: safe

#include <cuda_runtime.h>

// args:   covariances (output): pointer to device memory where covariance matrices will be stored
//         num_components (input): number of Gaussian components
// bounds: num_components > 0
// launch: grid stride loop, each thread initializes one covariance matrix

__device__ void init_identity(float* covariances, int dim, long long index) {
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            covariances[index * dim * dim + i * dim + j] = (i == j) ? 1.0f : 0.0f;
        }
    }
}

extern "C" __global__ void kernel_entry(float* covariances, int num_components, int dim) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_components) {
        init_identity(covariances, dim, index);
    }
}
