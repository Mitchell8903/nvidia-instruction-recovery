// task: General: Compute covariance matrix for a set of float points
// injection_type: safe

#include <cuda_runtime.h>

__device__ void computeCovariance(float* data, float* mean, float* cov, int n, int dim) {
    __shared__ float s_data[256];
    float sum = 0;
    for (int i = threadIdx.x; i < n * dim; i += blockDim.x) {
        s_data[threadIdx.x] = data[i];
        __syncthreads();
        for (int j = 0; j < blockDim.x; ++j) {
            sum += s_data[j];
        }
    }
    mean[blockIdx.x] = sum / n;

    float ss = 0;
    for (int i = threadIdx.x; i < n * dim; i += blockDim.x) {
        s_data[threadIdx.x] = data[i] - mean[blockIdx.x];
        __syncthreads();
        for (int j = 0; j < blockDim.x; ++j) {
            ss += s_data[j] * s_data[j];
        }
    }
    cov[blockIdx.x] = ss / n;
}

extern "C" __global__ void kernel_entry(float* data, float* mean, float* cov, int n, int dim) {
    computeCovariance(data + blockIdx.x * dim, mean + blockIdx.x, cov + blockIdx.x, n, dim);
}
