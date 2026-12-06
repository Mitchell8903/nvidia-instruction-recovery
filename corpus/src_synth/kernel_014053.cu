// task: Float 1D Data Standardization (mean-std scaling)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input float array to be standardized
// bounds: data size must be a multiple of blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x must match data size

__device__ __forceinline__ float mean(const float* data, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        sum += data[i];
    }
    return sum / n;
}

__device__ __forceinline__ float std_dev(const float* data, int n, float mean) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float diff = data[i] - mean;
        sum += diff * diff;
    }
    return sqrt(sum / n);
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Divergent thread condition
        float mean_val = mean(data, n);
        float std_dev_val = std_dev(data, n, mean_val);
        data[idx] = (data[idx] - mean_val) / std_dev_val;
    }
}
