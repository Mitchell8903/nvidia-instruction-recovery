// task: Adaptive filter strength calculation for deblocking (int8)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data, int8_t[width * height]
//         output: output image data, int8_t[width * height]
//         width: width of the image, int
//         height: height of the image, int
// bounds: width and height are positive integers
// launch: grid size (1, 1), block size (width, height)
extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;
    int8_t pixel_value = input[index];

    // Adaptive filter strength calculation
    int8_t sum = 0;
    int count = 0;

    // Check neighboring pixels
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
                count++;
            }
        }
    }

    // Calculate average
    float avg = static_cast<float>(sum) / count;

    // Apply adaptive filter strength
    output[index] = static_cast<int8_t>(pixel_value + (pixel_value - avg) * 0.5f);

    __syncthreads();  // Add synchronization barrier to fix the race
}
