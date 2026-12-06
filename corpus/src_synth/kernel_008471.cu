// task: Adjust Saturation of HSV image `float` in-place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   h_in - input HSV image, s_out - output adjusted saturation image, factor - saturation adjustment factor (0-2)
// bounds: h_in and s_out must be 3-channel float images with the same dimensions
// launch: grid-stride loop over pixels

__device__ float clamp(float val, float minVal, float maxVal) {
    return fmin(fmax(val, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(const float* h_in, float* s_out, float factor, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = (y * width + x) * 3;

    float s = h_in[idx + 1];
    // Removed __syncthreads()
    s_out[idx + 1] = clamp(s * factor, 0.0f, 1.0f);
}
