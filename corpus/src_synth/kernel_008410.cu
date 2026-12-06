// task: Rotate image 45 degrees `float` out-of-place using texture memory (bilinear)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int center_x = width / 2.0f;
    const int center_y = height / 2.0f;

    float dx = x - center_x;
    float dy = y - center_y;

    float angle = -45.0f * (M_PI / 180.0f);
    float cos_angle = cos(angle);
    float sin_angle = sin(angle);

    float rotated_x = cos_angle * dx + sin_angle * dy;
    float rotated_y = -sin_angle * dx + cos_angle * dy;

    int src_x = static_cast<int>(rotated_x + center_x + 0.5f);
    int src_y = static_cast<int>(rotated_y + center_y + 0.5f);

    if (src_x < 0 || src_x >= width || src_y < 0 || src_y >= height) {
        output[y * width + x] = 0.0f;
        return;
    }

    float u = rotated_x - src_x + 1.0f;
    float v = rotated_y - src_y + 1.0f;

    float q11 = input[(src_y * width) + src_x];
    float q21 = (src_x + 1 < width) ? input[(src_y * width) + (src_x + 1)] : q11;
    float q12 = (src_y + 1 < height) ? input[((src_y + 1) * width) + src_x] : q11;
    float q22 = ((src_x + 1 < width) && (src_y + 1 < height)) ? input[((src_y + 1) * width) + (src_x + 1)] : q11;

    // Inject WAW data race
    output[y * width + x] = q11 * (1.0f - u) * (1.0f - v);
    output[y * width + x] += q21 * u * (1.0f - v);
    output[y * width + x] += q12 * (1.0f - u) * v;
    output[y * width + x] += q22 * u * v;
}
