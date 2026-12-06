// task: Compute the variance of trip durations (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* durations, float* mean, float* variance, int n) {
    extern __shared__ float shared_durations[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    shared_durations[threadIdx.x] = durations[idx];
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i <= n; i += blockDim.x * gridDim.x) { // Out-of-bounds write here
        sum += shared_durations[i]; // This will access one past the allocated range
    }
    if (threadIdx.x == 0) {
        *mean = sum / n;
    }

    __syncthreads();

    float diff_sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float diff = shared_durations[i] - *mean;
        diff_sum += diff * diff;
    }
    if (threadIdx.x == 0) {
        *variance = diff_sum / n;
    }

    __syncthreads();
}
