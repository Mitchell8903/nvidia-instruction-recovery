// task: Find maximum coefficient in 2D wavelet transform using atomic operations (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float max_atomic(float current_max, float new_value) {
    return atomicMax((unsigned int*)&current_max, __float_as_uint(new_value));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float value = input[y * width + x];
        output[1] = max_atomic(output[0], value);  // OOB WRITE: accessing output[1]
    }
}
