// task: JPEG 8x8 IDCT with double precision for high quality decompression (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int width, int height) {
    // args:   input - input JPEG coefficients, output - output decompressed image, width - image width, height - image height
    // bounds: width and height are multiples of 8, input and output arrays have sufficient size
    // launch: one block per 8x8 tile

    int x = blockIdx.x * 8 + threadIdx.x;
    int y = blockIdx.y * 8 + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ double shared[64];
    int idx = threadIdx.y * 8 + threadIdx.x;

    // Load input coefficients into shared memory
    shared[idx] = input[y * width + x];

    __syncthreads();

    if (threadIdx.x < 4) {  // Inject barrier divergence by moving sync inside a branch
        __syncthreads();
    }

    // Perform IDCT on the block
    double idct_result = 0.0;
    for (int kx = 0; kx < 8; ++kx) {
        for (int ky = 0; ky < 8; ++ky) {
            double cos_kx_x = cos((2 * x + 1) * kx * M_PI / 16);
            double cos_ky_y = cos((2 * y + 1) * ky * M_PI / 16);
            idct_result += shared[ky * 8 + kx] * cos_kx_x * cos_ky_y;
        }
    }

    // Normalize the result
    idct_result *= (4.0 / 16.0);

    output[y * width + x] = idct_result;
}
