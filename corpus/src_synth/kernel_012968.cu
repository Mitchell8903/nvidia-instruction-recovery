// task: Compute variance of a float vector
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        sum += data[i];
    }
    __syncthreads();

    float mean = sum / n;
    sum = 0.0f;
    if (threadIdx.x % 2 == 0) { // divergent condition
        for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
            sum += (data[i] - mean) * (data[i] - mean);
        }
    }
    __syncthreads();

    float variance = sum / n;
    data[idx] = variance;
}
