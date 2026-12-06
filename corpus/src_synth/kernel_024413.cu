// task: Bilinear 2D interpolation of seismic data slice (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float v00, float v10, float v01, float v11, float x, float y) {
    float dx = x - floor(x);
    float dy = y - floor(y);
    return (1.0f - dx) * ((1.0f - dy) * v00 + dy * v10) + dx * ((1.0f - dy) * v01 + dy * v11);
}

extern "C" __global__ void kernel_entry(
    float* output, 
    const float* input, 
    int width, 
    int height, 
    float x_scale, 
    float y_scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        float scale_x_inv = 1.0f / x_scale;
        float scale_y_inv = 1.0f / y_scale;

        float x_float = x * scale_x_inv;
        float y_float = y * scale_y_inv;

        int x_floor = (int)x_float;
        int x_ceil = min(x_floor + 1, width - 1);
        int y_floor = (int)y_float;
        int y_ceil = min(y_floor + 1, height - 1);

        float v00 = input[y_floor * width + x_floor];
        float v10 = input[y_floor * width + x_ceil];
        float v01 = input[y_ceil * width + x_floor];
        float v11 = input[y_ceil * width + x_ceil];

        output[idx] = interpolate(v00, v10, v01, v11, x_float - x_floor, y_float - y_floor); // Removed __syncthreads()
    }
}
