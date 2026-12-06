// task: Simulate `double` print-and-scan attack using image degradation models.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_image: input image data as float pointer
// bounds: input_image dimensions are width x height, both positive
// launch: gridDim.x = (width + 255) / 256, blockDim.x = 256
extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Simulate image degradation model: add Gaussian noise
        float noise = __sinf(x * 0.1f) * __cosf(y * 0.1f);
        output_image[y * width + x] = input_image[y * width + x] + noise; // Removed __syncthreads() here
    }
}
