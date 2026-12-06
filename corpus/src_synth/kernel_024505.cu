// task: Compute Root Mean Squared Error (RMSE) for float data.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float squared_error(float a, float b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(const float* predicted, const float* actual, int n, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_err[256];
    shared_err[threadIdx.x] = squared_error(predicted[idx], actual[idx]);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_err[threadIdx.x] += shared_err[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_err[0] / n; // Intentional out-of-bounds write
    }
}
