// task: Background subtraction (float, static background model)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_frame (input frame), background_model (background model), output_frame (output frame)
// bounds: input_frame and background_model must have the same dimensions
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float abs_diff(float a, float b) {
    return a > b ? a - b : b - a;
}

extern "C" __global__ void kernel_entry(float* input_frame, float* background_model, float* output_frame, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idx = static_cast<long long>(y) * width + x;

    if (x <= width && y < height) { // Out-of-bounds read introduced here
        float diff = abs_diff(input_frame[idx], background_model[idx]);
        output_frame[idx] = diff;
    }
}
