// task: Compute SURF scale-space layer for 21x21 box filter (float32, integral images)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_image: Input image data
//        output_image: Output image data
// bounds: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
// launch: 1D launch with dynamic shared memory per block
extern "C" __global__ void kernel_entry(float* input_image, float* output_image) {
    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[23][23];

    // Load data into shared memory
    int idx = y * width + x;
    shared[threadIdx.y + 10][threadIdx.x + 10] = input_image[idx];
    if (threadIdx.y == 0) {
        shared[9][threadIdx.x + 10] = input_image[idx - width];
    }
    if (threadIdx.y == blockDim.y - 1) {
        shared[threadIdx.y + 11][threadIdx.x + 10] = input_image[idx + width];
    }

    // Remove the synchronization barrier to introduce WAR data race
    // __syncthreads();

    // Compute the SURF scale-space layer using a 21x21 box filter
    float sum = 0.0f;
    for (int i = -10; i <= 10; ++i) {
        for (int j = -10; j <= 10; ++j) {
            sum += shared[threadIdx.y + i + 10][threadIdx.x + j + 10];
        }
    }

    // Store the result
    output_image[idx] = sum / (21.0f * 21.0f);
}
