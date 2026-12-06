// task: Compute covariance matrix for 3D point (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input 3D points
// bounds: n_points is a multiple of blockDim.x * gridDim.x
// launch: dim3 blockDim(16); dim3 gridDim((n_points + blockDim.x - 1) / blockDim.x);
extern "C" __global__ void kernel_entry(float* data, float* mean, float* covariance, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // Calculate mean
    __shared__ float shared_mean[3];
    shared_mean[threadIdx.x] = 0.0f;
    for (int i = 0; i < 3; ++i) {
        shared_mean[i] += data[idx * 3 + i];
    }
    __syncthreads();
    mean[idx] = shared_mean[threadIdx.x]; // WAW race introduced here

    // Calculate covariance
    float shared_cov[3][3] = {{0.0f}};
    for (int i = 0; i < 3; ++i) {
        shared_cov[i][threadIdx.x % 3] += (data[idx * 3 + i] - mean[idx]) * (data[idx * 3 + (i + 1) % 3] - mean[idx]);
    }
    __syncthreads();
    for (int k = 0; k < 3; ++k) {
        covariance[idx * 9 + k] += shared_cov[k][threadIdx.x];
    }
}
