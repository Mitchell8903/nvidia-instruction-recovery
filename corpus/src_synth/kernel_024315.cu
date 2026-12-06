// task: Bilinear 2D image interpolation with `__saturatef` for output clamping (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input image data, width: int image width, height: int image height, x: float x coordinate, y: float y coordinate
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride loop, any positive grid/block size
extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height, float x, float y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float u = fmodf(x, 1.0f);
    float v = fmodf(y, 1.0f);
    int x1 = __float2int_rn(u * (width - 1));
    int y1 = __float2int_rn(v * (height - 1));
    int x2 = min(x1 + 1, width - 1);
    int y2 = min(y1 + 1, height - 1);

    float q11 = input[y1 * width + x1];
    float q12 = input[y2 * width + x1]; // Removed __syncthreads() here
    float q21 = input[y1 * width + x2];
    float q22 = input[y2 * width + x2];

    float u_diff = u - __float2int_rn(u);
    float v_diff = v - __float2int_rn(v);

    float interpolated_value = (1.0f - u_diff) * ((1.0f - v_diff) * q11 + v_diff * q21) +
                               u_diff * ((1.0f - v_diff) * q12 + v_diff * q22);

    output[idx] = __saturatef(interpolated_value);
}
