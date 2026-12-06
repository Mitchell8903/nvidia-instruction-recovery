// task: Perform zero-crossing detection on Laplacian filtered float image
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_image: float* - Pointer to the input image data
//         output_image: float* - Pointer to the output image data
//         width: int - Width of the image in pixels
//         height: int - Height of the image in pixels
// bounds: Each pixel has 8 neighboring pixels within bounds
// launch: grid-stride loop with bounds checking

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    const int idx = y * width + x;

    float laplacian_value = 0.0f;
    laplacian_value += input_image[idx - width - 1]; // Top-left
    laplacian_value += input_image[idx - width];   // Top
    laplacian_value += input_image[idx - width + 1]; // Top-right
    laplacian_value += input_image[idx - 1];      // Left
    laplacian_value += -4.0f * input_image[idx]; // Center
    laplacian_value += input_image[idx + 1];     // Right
    laplacian_value += input_image[idx + width - 1]; // Bottom-left
    laplacian_value += input_image[idx + width];   // Bottom
    laplacian_value += input_image[idx + width + 1]; // Bottom-right

    if (laplacian_value > 0.0f) {
        output_image[idx] = threadIdx.x; // Write-after-write race here
    } else {
        output_image[idx] = 0.0f;
    }
}
