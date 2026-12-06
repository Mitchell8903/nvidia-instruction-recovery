// task: Bilinear 2D image interpolation (float) into a `__shared__` memory buffer
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_image, int input_width, int input_height, float* output, int output_width, int output_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= output_width || y >= output_height) return;

    const float u = (float)x / (output_width - 1);
    const float v = (float)y / (output_height - 1);

    const int x0 = floorf(u * (input_width - 1));
    const int y0 = floorf(v * (input_height - 1));
    const int x1 = min(x0 + 1, input_width - 1);
    const int y1 = min(y0 + 1, input_height - 1);

    const float dx = u * (input_width - 1) - x0;
    const float dy = v * (input_height - 1) - y0;

    __shared__ float shared_image[2][2];

    shared_image[0][0] = input_image[y0 * input_width + x0];
    shared_image[0][1] = input_image[y0 * input_width + x1];
    shared_image[1][0] = input_image[y1 * input_width + x0];
    shared_image[1][1] = input_image[y1 * input_width + x1];

    // Removed __syncthreads()

    const float interpolated_value = 
        (1.0f - dx) * (1.0f - dy) * shared_image[0][0] +
        dx * (1.0f - dy) * shared_image[0][1] +
        (1.0f - dx) * dy * shared_image[1][0] +
        dx * dy * shared_image[1][1];

    output[y * output_width + x] = interpolated_value;
}
