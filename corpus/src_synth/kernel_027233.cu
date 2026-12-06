// task: Perform 8x8 Inverse DCT (half precision, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, const char* input) {
    // args:   output: pointer to the output array (half precision), input: pointer to the input array (half precision)
    // bounds: output[8x8], input[8x8]
    // launch: gridDim.x * blockDim.x = 16, blockDim.y = 16

    __shared__ char shared_input[64];
    __shared__ char shared_output[64];

    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 8 && col < 8) {
        // Load data into shared memory
        shared_input[threadIdx.y * 8 + threadIdx.x] = input[row * 8 + col];
    }

    __syncthreads();

    if (threadIdx.y < 8 && threadIdx.x < 8) {
        // Perform inverse DCT on the block
        float dct_value = 0.0f;
        for (int u = 0; u < 8; ++u) {
            for (int v = 0; v < 8; ++v) {
                dct_value += (float)(shared_input[u * 8 + v]) * cos(((2.0 * threadIdx.x + 1.0) * u * M_PI) / 16.0f) *
                              cos(((2.0 * threadIdx.y + 1.0) * v * M_PI) / 16.0f);
            }
        }

        // Store result back to global memory
        output[row * 8 + col] = (char)dct_value;
    }
}
