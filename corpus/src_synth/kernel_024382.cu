// task: Hermite 1D interpolation (cubic, float, with derivative data)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values - input array of float values
// bounds: 0 <= idx < width * height, width > 0, height > 0
// launch: width * height threads in a grid

extern "C" __global__ void kernel_entry(float* __restrict__ values, const int width, const int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    // Bounds check for Hermite interpolation
    if (x < 2 || x > width - 3 || y < 2 || y > height - 3) {
        values[idx] = 0.0f; // Set out-of-bounds values to zero
        return;
    }

    const int px = x * 4; // Assuming each value is stored every 4 elements for Hermite interpolation data
    float p[4], m[4];
    for (int i = -1; i <= 2; ++i) {
        p[i + 1] = values[(y + i) * width * 4 + px]; // Positional data
        m[i + 1] = values[(y + i) * width * 4 + px + 1]; // Derivative data
    }

    float t = x - (x / 2);
    float t2 = t * t;
    float t3 = t2 * t;
    float h00 = 2 * t3 - 3 * t2 + 1;
    float h10 = t3 - 2 * t2 + t;
    float h01 = -2 * t3 + 3 * t2;
    float h11 = t3 - t2;

    float interpolated_value = (
        h00 * p[1] +
        h10 * (3.0f * m[1] - 2.0f * p[1] - p[0]) +
        h01 * (p[2] + p[1] - 3.0f * m[1]) +
        h11 * (2.0f * m[2] - m[1] - p[1])
    );

    // Introduce out-of-bounds write
    values[idx + 1] = interpolated_value; // Write into the element one past the allocated range
}
