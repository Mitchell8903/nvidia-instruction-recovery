// task: Bilinear scaling (float, upscaling)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float v00, float v10, float v01, float v11, float u, float v) {
    return (1 - u) * ((1 - v) * v00 + v * v01) + u * ((1 - v) * v10 + v * v11);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width_in, int height_in, int width_out, int height_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width_out && y < height_out) {
        float u = static_cast<float>(x) / (width_out - 1);
        float v = static_cast<float>(y) / (height_out - 1);

        int x0 = static_cast<int>(u * (width_in - 1));
        int x1 = min(x0 + 1, width_in - 1);
        int y0 = static_cast<int>(v * (height_in - 1));
        int y1 = min(y0 + 1, height_in - 1);

        float v00 = input[y0 * width_in + x0];
        __syncthreads(); // Missing synchronization barrier
        float interpolated_value = interpolate(v00, input[y0 * width_in + x1],
                                              input[y1 * width_in + x0], input[y1 * width_in + x1], u - x0, v - y0);
        output[y * width_out + x] = interpolated_value;
    }
}
