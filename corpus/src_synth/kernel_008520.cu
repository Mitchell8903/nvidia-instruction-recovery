// task: Cartoon effect (combine edge detection and color quantization) `uint8` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, width: width of the image, height: height of the image, out: output image data
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(const unsigned char* in, int width, int height, unsigned char* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const unsigned char r = in[idx * 3];
    const unsigned char g = in[idx * 3 + 1];
    const unsigned char b = in[idx * 3 + 2];

    // Edge detection
    float edgeIntensity = 0.0f;
    if (x > 0) {
        edgeIntensity += abs(in[(idx - 1) * 3] - r);
        edgeIntensity += abs(in[(idx - 1) * 3 + 1] - g);
        edgeIntensity += abs(in[(idx - 1) * 3 + 2] - b);
    }
    if (x < width - 1) {
        edgeIntensity += abs(in[(idx + 1) * 3] - r);
        edgeIntensity += abs(in[(idx + 1) * 3 + 1] - g);
        edgeIntensity += abs(in[(idx + 1) * 3 + 2] - b);
    }
    if (y > 0) {
        edgeIntensity += abs(in[(idx - width) * 3] - r);
        edgeIntensity += abs(in[(idx - width) * 3 + 1] - g);
        edgeIntensity += abs(in[(idx - width) * 3 + 2] - b);
    }
    if (y < height - 1) {
        edgeIntensity += abs(in[(idx + width) * 3] - r);
        edgeIntensity += abs(in[(idx + width) * 3 + 1] - g);
        edgeIntensity += abs(in[(idx + width) * 3 + 2] - b);
    }

    // Color quantization
    const int colorCount = 4;
    float minDistance = __FLT_MAX__;
    unsigned char quantizedColor[3];
    for (int i = 0; i < colorCount; ++i) {
        float distance = sqrtf((r - (i % colorCount * 64 + 127)) * (r - (i % colorCount * 64 + 127))
                               + (g - (i / colorCount * 64 + 32)) * (g - (i / colorCount * 64 + 32))
                               + (b - (i / colorCount * 64 + 0)) * (b - (i / colorCount * 64 + 0)));
        if (distance < minDistance) {
            minDistance = distance;
            quantizedColor[0] = i % colorCount * 64 + 127;
            quantizedColor[1] = i / colorCount * 64 + 32;
            quantizedColor[2] = i / colorCount * 64 + 0;
        }
    }

    // Apply cartoon effect
    if (edgeIntensity > 10.0f) {
        out[idx * 3] = r;
        out[idx * 3 + 1] = g;
        out[idx * 3 + 2] = b;
    } else {
        out[idx * 3] = quantizedColor[0];
        out[idx * 3 + 1] = quantizedColor[1];
        out[idx * 3 + 2] = quantizedColor[2];
    }
}
