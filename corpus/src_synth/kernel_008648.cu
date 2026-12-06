// task: Image rotation (float, 90 degrees clockwise, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, output: rotated image data
// bounds: input and output have the same dimensions
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols

__device__ float clamp(float value) {
    return fmaxf(0.0f, fminf(value, 255.0f));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int input_idx = y * width + x;
        const int output_idx = (width - 1 - x) * height + y;
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        output[output_idx] = clamp(input[input_idx]);
    }
}
