// task: Linear 1D extrapolation (float, beyond end point)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input float value to extrapolate
// bounds: none
// launch: grid stride loop, no shared memory needed

__device__ float linear_extrapolate(float* data, int size, float x) {
    if (x < 0 || x >= size) {
        return 0.0f; // Bounds check and default value
    }
    int index = __float2int_rn(x);
    float frac = x - index;
    if (index == size - 1) {
        return data[size - 1]; // Handle last point without accessing out-of-bounds memory
    }
    __syncthreads(); // Remove this line to introduce the race condition
    return data[index] + frac * (data[index + 1] - data[index]);
}

extern "C" __global__ void kernel_entry(float* data, int size, float* result, float x) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        result[idx] = linear_extrapolate(data, size, x);
    }
}
