// task: Apply `float` Gaussian filter to a 2D intensity map using `shared memory`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   intensity_map: input 2D float array representing the intensity map,
//         output_map: output 2D float array where the filtered image will be stored,
//         width: integer representing the width of the input and output maps,
//         height: integer representing the height of the input and output maps,
//         sigma: float representing the standard deviation for the Gaussian kernel
// bounds: width and height must be positive, sigma must be positive
// launch: grid size (height / 16 + 1) x (width / 16 + 1), block size 16x16

extern "C" __global__ void kernel_entry(float* intensity_map, float* output_map, int width, int height, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[16][16];
    int idx = threadIdx.x + threadIdx.y * blockDim.x;

    // Load data into shared memory
    for (int i = 0; i < 16; ++i) {
        if (y - 8 + i >= 0 && y - 8 + i < height) {
            shared[i][threadIdx.x] = intensity_map[(y - 8 + i) * width + x];
        } else {
            shared[i][threadIdx.x] = 0.0f;
        }
    }

    // Apply Gaussian filter
    float sum = 0.0f;
    for (int i = -8; i <= 8; ++i) {
        for (int j = -8; j <= 8; ++j) {
            int sx = threadIdx.x + j;
            int sy = threadIdx.y + i;

            if (sx >= 16 || sy >= 16) continue;

            float distance = sqrtf(i * i + j * j);
            float weight = expf(-0.5f * distance * distance / (sigma * sigma)) / (2.0f * M_PI * sigma * sigma);
            sum += shared[sy][sx] * weight;
        }
    }

    // Store result in output map
    if (x < width && y < height) {
        output_map[y * width + x] = sum;
    }
}
