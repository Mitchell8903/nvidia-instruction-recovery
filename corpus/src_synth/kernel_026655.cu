// task: Grayscale 4K uint8_t image to 32x32 float, then compute 8x8 DCT using texture reads
// injection_type: war_data_race

#include <cuda_runtime.h>

#define WIDTH 3840
#define HEIGHT 2160
#define BLOCK_SIZE 16
#define OUTPUT_WIDTH 32
#define OUTPUT_HEIGHT 32
#define DCT_BLOCK_SIZE 8

// args:   input_image: pointer to the input 4K uint8_t grayscale image
// bounds: input_image points to a valid image of dimensions WIDTH x HEIGHT
// launch: (WIDTH + BLOCK_SIZE - 1) / BLOCK_SIZE * (HEIGHT + BLOCK_SIZE - 1) / BLOCK_SIZE
extern "C" __global__ void kernel_entry(const unsigned char* input_image, float* output_dct, const float* dct_matrix) {
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Calculate global indices
    long long idx_x = (long long)bx * blockDim.x + tx;
    long long idx_y = (long long)by * blockDim.y + ty;

    // Bounds check for input image
    if (idx_x >= WIDTH || idx_y >= HEIGHT) return;

    // Read pixel value and convert to float
    float pixel_value = static_cast<float>(input_image[idx_y * WIDTH + idx_x]);

    // Shared memory for intermediate values
    __shared__ float shared_pixel[BLOCK_SIZE][BLOCK_SIZE];
    shared_pixel[ty][tx] = pixel_value;
    // Removed __syncthreads()

    // DCT computation using texture reads and dct_matrix
    float dct_result = 0.0f;
    for (int k = 0; k < BLOCK_SIZE; ++k) {
        dct_result += dct_matrix[ty * BLOCK_SIZE + k] * shared_pixel[k][tx];
    }

    // Shared memory for output values
    __shared__ float shared_dct[DCT_BLOCK_SIZE][DCT_BLOCK_SIZE];
    if (tx < DCT_BLOCK_SIZE && ty < DCT_BLOCK_SIZE) {
        shared_dct[ty][tx] = dct_result;
    }
    __syncthreads();

    // Reduce to 8x8 block
    for (int s = BLOCK_SIZE / 2; s > 0; s /= 2) {
        if (tx < s && ty < s) {
            shared_dct[ty][tx] += shared_dct[ty + s][tx];
            shared_dct[ty][tx] += shared_dct[ty][tx + s];
        }
        __syncthreads();
    }

    // Write to global memory
    if (tx == 0 && ty == 0) {
        output_dct[(by / DCT_BLOCK_SIZE) * OUTPUT_WIDTH * DCT_BLOCK_SIZE + (bx / DCT_BLOCK_SIZE) * DCT_BLOCK_SIZE + by % DCT_BLOCK_SIZE * DCT_BLOCK_SIZE + tx % DCT_BLOCK_SIZE] = shared_dct[ty][tx];
    }
}
