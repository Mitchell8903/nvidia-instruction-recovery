// task: CEM apply a low-pass filter to field data (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input float field data, size: number of elements in field
// bounds: size > 0
// launch: grid-stride loop, block size multiple of 32

__device__ float low_pass_filter(float center, float left, float right) {
    return (center + left + right) / 3.0f;
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < size) {
        float left = (index > 0) ? input[index - 1] : input[index];
        float right = (index < size - 1) ? input[index + 1] : input[index];
        float center = input[index];

        __syncthreads();

        // WAW race injection
        input[index] = low_pass_filter(center, left, right);  // Removed atomic operation and if guard
    }
}
