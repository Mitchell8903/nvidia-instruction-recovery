// task: Inverse 4x4 integer DCT (int16 to int8)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const short* input,
    int16_t* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Inverse DCT for a single pixel
    float c1 = 0.707106781f; // sqrt(2)/2
    float scale = 4.0f;
    float s[4][4];

    for (int k = 0; k < 4; ++k) {
        for (int l = 0; l < 4; ++l) {
            int idx = (y + k * height / 4) * width * 2 + (x + l * width / 4) * 2;
            s[k][l] = input[idx]; // OOB READ: idx is one past the end of the allocated buffer
        }
    }

    float result[4][4];

    for (int k = 0; k < 4; ++k) {
        for (int l = 0; l < 4; ++l) {
            float sum = 0.0f;
            for (int u = 0; u < 4; ++u) {
                for (int v = 0; v < 4; ++v) {
                    float cos_u = cos((2 * x + 1) * u * M_PI / (2 * width));
                    float cos_v = cos((2 * y + 1) * v * M_PI / (2 * height));
                    sum += s[u][v] * cos_u * cos_v;
                }
            }
            result[k][l] = sum * scale / (4.0f * 4.0f);
        }
    }

    int output_idx = y * width + x;
    output[output_idx] = static_cast<int8_t>(round(result[0][0]));
}
