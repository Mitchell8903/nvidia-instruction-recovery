// task: Calculate vehicle "nervousness" or lane change propensity (float)
// injection_type: oob_write

// args:   in_data: float* - input data array, each element represents a vehicle's speed
// bounds: gridDim.x * blockDim.x should be at least equal to the size of in_data
// launch: 1D block, any number of blocks

#include <cuda_runtime.h>

__device__ float calculate_nervousness(float speed) {
    if (speed > 60.0f) {
        return 1.0f;
    } else if (speed > 40.0f) {
        return 0.5f * (speed - 40.0f) / 20.0f;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_nervousness) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    float speed = in_data[idx];
    out_nervousness[idx + 1] = calculate_nervousness(speed); // Out-of-bounds write

    __syncthreads();
}
