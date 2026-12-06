// task: Float 1D Vector Clipping (min/max)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input/output 1D array of floats, size N
// bounds: N > 0
// launch: grid-stride loop with blockDim.x <= N

__device__ float clip(float value, float min_val, float max_val) {
    if (value < min_val) return min_val;
    if (value > max_val) return max_val;
    return value;
}

extern "C" __global__ void kernel_entry(float* data, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // WAW race introduced here
    data[idx] = clip(data[idx], min_val, max_val);
}
