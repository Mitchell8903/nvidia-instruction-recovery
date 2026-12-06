// task: Deinterlacing (edge-guided interpolation, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input image data, width: Image width, height: Image height
// bounds: width > 0, height > 0
// launch: grid stride loop

__device__ float interpolate(float a, float b, float t) {
    return a * (1 - t) + b * t;
}

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float pixel_value = 0.0f;
    int valid_neighbors = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            const int nx = x + dx;
            const int ny = y + dy;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                pixel_value += input[ny * width + nx]; // Removed atomicAdd
                valid_neighbors++;
            }
        }
    }

    if (valid_neighbors > 0) {
        pixel_value /= static_cast<float>(valid_neighbors);
    } else {
        pixel_value = input[y * width + x]; // Use current pixel value if no neighbors are valid
    }

    input[y * width + x] = pixel_value; // Removed atomicExch or atomicCAS
}
