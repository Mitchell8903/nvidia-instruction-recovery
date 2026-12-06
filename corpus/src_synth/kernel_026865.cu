// task: Apply 2D Daubechies D4 wavelet transform on 32x32 float image (3 levels), in-place, for a single image
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_image: pointer to 32x32 float image, levels: number of wavelet levels
// bounds: input_image is a valid pointer to 32x32 float data, levels is 1, 2, or 3
// launch: grid size must be (1,1), block size must be (32,32)

extern "C" __global__ void kernel_entry(float* input_image, int levels) {
    const int width = 32;
    const int height = 32;
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= width * height) return;

    for (int level = 0; level < levels; ++level) {
        int half_width = width >> (level + 1);
        int half_height = height >> (level + 1);

        __shared__ float shared_buffer[32][32];

        // Load data into shared memory
        if (idx < half_width * half_height) {
            int row = idx / half_width;
            int col = idx % half_width;
            shared_buffer[row][col] = input_image[row * width + col];
        }
        __syncthreads();

        // Perform wavelet transform on shared data
        for (int i = 0; i < half_height; ++i) {
            for (int j = 0; j < half_width; ++j) {
                float a = (shared_buffer[i][j] + shared_buffer[i][j + half_width]) * 0.5f;
                float b = (shared_buffer[i][j] - shared_buffer[i][j + half_width]) * 0.5f;
                // WAW data race vulnerability: non-atomic write
                shared_buffer[i][j] = a;
                shared_buffer[i][j + half_width] = b; // Race here with previous line
            }
        }

        __syncthreads();

        // Write back to global memory
        if (idx < half_width * half_height) {
            int row = idx / half_width;
            int col = idx % half_width;
            input_image[row * width + col] = shared_buffer[row][col];
        }
    }
}
