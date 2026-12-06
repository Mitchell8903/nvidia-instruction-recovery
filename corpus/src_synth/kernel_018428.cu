// task: Batch Normalization inference (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input data, n - number of elements in x, mean - precomputed mean, var - precomputed variance, beta - batch normalization parameters, gamma - batch normalization parameters
// bounds: x and y must be large enough to hold at least n elements, mean and var are computed outside the kernel, beta and gamma have the same size as x
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(const float* x, const float* mean, const float* var, const float* beta, const float* gamma, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Divergent thread condition
        __syncthreads(); // Barrier inside divergent branch
    }
    if (idx < n) {
        y[idx] = (x[idx] - mean[0]) / sqrt(var[0] + 1e-5f) * gamma[0] + beta[0];
    }
}
