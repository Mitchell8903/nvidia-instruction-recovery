// task: Sort `float` array, then normalize values to a 0-1 range
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int n) {
    // bounds: 0 <= i < n
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_val = __shfl_sync(0xFFFFFFFF, data[idx], 0);
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        float val = __shfl_down_sync(0xFFFFFFFF, data[idx], s);
        if (threadIdx.x < s && val < min_val) min_val = val;
    }
    // Remove the if condition to allow concurrent writes
    data[idx] = min_val;

    float max_val = __shfl_sync(0xFFFFFFFF, data[idx], 0);
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        float val = __shfl_down_sync(0xFFFFFFFF, data[idx], s);
        if (threadIdx.x < s && val > max_val) max_val = val;
    }
    // Remove the if condition to allow concurrent writes
    data[idx] = max_val;

    __syncthreads();

    if (min_val != max_val) {
        data[idx] = (data[idx] - min_val) / (max_val - min_val);
    } else {
        data[idx] = 0.5f; // Handle case where all values are the same
    }

    __syncthreads();
}
