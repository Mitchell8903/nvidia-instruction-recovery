// task: Bilinear 2D image interpolation (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_image: input 2D image data, float*; width: image width, int; height: image height, int; x: input x coordinate, float; y: input y coordinate, float; output_value: output interpolated value, float*
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float bilinear_interpolate(float* input_image, int width, int height, float x, float y) {
    int x_floor = static_cast<int>(x);
    int y_floor = static_cast<int>(y);
    float x_frac = x - x_floor;
    float y_frac = y - y_floor;

    if (x_floor < 0 || x_floor >= width - 1 || y_floor < 0 || y_floor >= height - 1) {
        return 0.0f; // Clamp out of bounds
    }

    int index00 = (y_floor * width + x_floor);
    int index01 = (y_floor * width + (x_floor + 1));
    int index10 = ((y_floor + 1) * width + x_floor);
    int index11 = ((y_floor + 1) * width + (x_floor + 1));

    float value00 = input_image[index00];
    float value01 = input_image[index01];
    float value10 = input_image[index10];
    float value11 = input_image[index11];

    float top = value00 * (1.0f - x_frac) + value01 * x_frac;
    float bottom = value10 * (1.0f - x_frac) + value11 * x_frac;

    return top * (1.0f - y_frac) + bottom * y_frac;
}

extern "C" __global__ void kernel_entry(float* input_image, int width, int height, float* output, const float* coordinates, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_points) {
        float x = coordinates[idx * 2];
        float y = coordinates[idx * 2 + 1];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        output[idx] = bilinear_interpolate(input_image, width, height, x, y);
    }
}
