// task: Zoom blur effect `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    float zoom_factor
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float new_x = interpolate(x, x + zoom_factor * (width - 1 - x), 0.5f);
        float new_y = interpolate(y, y + zoom_factor * (height - 1 - y), 0.5f);

        int nearest_x = __float2int_rn(new_x);
        int nearest_y = __float2int_rn(new_y);

        if (nearest_x >= 0 && nearest_x < width &&
            nearest_y >= 0 && nearest_y < height) {
            output[y * width + x] = input[nearest_y * width + nearest_x]; // Race condition here
        } else {
            output[y * width + x] = 0.0f;
        }
    }
}
