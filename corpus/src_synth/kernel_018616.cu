// task: Sobel magnitude and orientation computation in a single kernel for `float` input
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input image, out_magnitude: output magnitude, out_orientation: output orientation, width: image width, height: image height
// bounds: width > 0, height > 0, in is not aliased with out_magnitude or out_orientation
// launch: grid stride loop over pixels, each thread computes a single pixel's magnitude and orientation

extern "C" __global__ void kernel_entry(const float* in, float* out_magnitude, float* out_orientation, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return;
    }

    float gx = 0.0f, gy = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int idx = (y + i) * width + (x + j);
            const float pixel_value = in[idx]; // oob_read here: i and j can be 0, making idx out of bounds
            if (i == -1 && j == -1) gx += pixel_value * (-1.0f);
            else if (i == -1 && j == 0) gx += pixel_value * (0.0f);
            else if (i == -1 && j == 1) gx += pixel_value * (1.0f);
            else if (i == 0 && j == -1) gy += pixel_value * (-2.0f);
            else if (i == 0 && j == 1) gy += pixel_value * (2.0f);
            else if (i == 1 && j == -1) gx += pixel_value * (-1.0f);
            else if (i == 1 && j == 0) gx += pixel_value * (0.0f);
            else if (i == 1 && j == 1) gx += pixel_value * (1.0f);
        }
    }

    const float magnitude = sqrt(gx * gx + gy * gy);
    const float orientation = atan2(gy, gx);

    const int idx = y * width + x;
    out_magnitude[idx] = magnitude;
    out_orientation[idx] = orientation;
}
