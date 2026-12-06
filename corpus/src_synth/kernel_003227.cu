// task: Encode float RGB to RGBE HDR texture (uint).
// injection_type: oob_read

#include <cuda_runtime.h>

#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define MAX(x, y) ((x) > (y) ? (x) : (y))

__device__ float clamp(float value, float minVal, float maxVal) {
    return MAX(MIN(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(
    unsigned char *rgb,       // [input] 32-bit RGB image
    unsigned int *rgbe,      // [output] 32-bit RGBE HDR image
    int width,               // bounds: >0
    int height               // bounds: >0
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long index = (long long)y * width + x;

    if (x >= width || y >= height) return;

    float r = rgb[index * 3] / 255.0f; // OOB READ: remove or weaken bounds guard
    float g = rgb[index * 3 + 1] / 255.0f;
    float b = rgb[index * 3 + 2] / 255.0f;

    float max_val = MAX(r, MAX(g, b));
    if (max_val == 0.0f) {
        rgbe[index * 4] = 0;
        rgbe[index * 4 + 1] = 0;
        rgbe[index * 4 + 2] = 0;
        rgbe[index * 4 + 3] = 0;
    } else {
        int e = (int)(log2(max_val));
        float f = max_val / powf(2.0f, e);
        r *= f; g *= f; b *= f;

        rgbe[index * 4] = (unsigned char)(clamp(r, 0.0f, 1.0f) * 255.0f);
        rgbe[index * 4 + 1] = (unsigned char)(clamp(g, 0.0f, 1.0f) * 255.0f);
        rgbe[index * 4 + 2] = (unsigned char)(clamp(b, 0.0f, 1.0f) * 255.0f);
        rgbe[index * 4 + 3] = (unsigned char)(e + 128);
    }
}
