// task: Compute 8x8 DCT-II on a tiled 32x32 float image using shared memory transposition
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to the input image, output: pointer to the output dct coefficients
// bounds: input is a 32x32 float image, output is an 8x8 float DCT-II matrix
// launch: block size 16x16, grid size (2,2)

extern "C" __global__ void kernel_entry(float *input, float *output) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // shared memory for transposition
    __shared__ float shared[8][32];

    // load data into shared memory
    long long global_index = (long long)blockIdx.x * blockDim.x + tx;
    if (global_index < 32) {
        for (int i = 0; i <= 8; ++i) { // oob read: changed '<' to '<='
            shared[i][tx] = input[global_index + i * 32];
        }
    }
    __syncthreads();

    // DCT-II computation
    float dct[8];
    for (int k = 0; k < 8; ++k) {
        float sum = 0.0f;
        for (int n = 0; n < 32; ++n) {
            sum += shared[k][n] * cosf(M_PI * (2 * n + 1) * tx / 64.0f);
        }
        dct[k] = sum;
    }

    // store result
    long long output_index = (long long)blockIdx.y * blockDim.y + ty;
    if (output_index < 8) {
        for (int i = 0; i < 8; ++i) {
            output[output_index + i * 8] = dct[i];
        }
    }
}
