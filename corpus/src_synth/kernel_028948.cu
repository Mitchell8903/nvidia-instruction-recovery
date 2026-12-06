// task: Point cloud colorization by height (float, float to RGB mapping)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points: pointer to input point coordinates (x, y, z), colors: pointer to output colors (r, g, b)
// bounds: points has at least numPoints elements, colors has at least numPoints elements
// launch: each thread processes one point

__device__ float heightToColor(float height) {
    const float maxHeight = 100.0f;
    const float minHeight = -50.0f;
    if (height > maxHeight) return 1.0f;
    if (height < minHeight) return 0.0f;
    return (height - minHeight) / (maxHeight - minHeight);
}

__device__ void colorFromHSV(float h, float s, float v, float *r, float *g, float *b) {
    const int i = static_cast<int>(h * 6);
    float f = h * 6 - i;
    float p = v * (1.0f - s);
    float q = v * (1.0f - f * s);
    float t = v * (1.0f - (1.0f - f) * s);

    switch (i % 6) {
        case 0: *r = v, *g = t, *b = p; break;
        case 1: *r = q, *g = v, *b = p; break;
        case 2: *r = p, *g = v, *b = t; break;
        case 3: *r = p, *g = q, *b = v; break;
        case 4: *r = t, *g = p, *b = v; break;
        case 5: *r = v, *g = p, *b = q; break;
    }
}

extern "C" __global__ void kernel_entry(float* points, float* colors, int numPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numPoints) return;

    const float x = points[idx * 3];
    const float y = points[idx * 3 + 1];
    const float z = points[idx * 3 + 2];

    // Convert height to color
    const float h = heightToColor(z);
    const float s = 0.8f;
    const float v = 0.7f;

    // Convert HSV to RGB
    colorFromHSV(h, s, v, &colors[idx * 3], &colors[idx * 3 + 1], &colors[idx * 3 + 2]);
}
