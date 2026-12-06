// task: Forward 2D Haar wavelet transform 4x4 (int16, 1 level)
// injection_type: raw_data_race

// args:   input: input 4x4 matrix of int16_t, output: output 4x4 matrix of int16_t
// bounds: gridDim.x and blockDim.x must be at least 2
// launch: (2,2) grid size with block size (2,2)

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= 4 || idy >= 4) return;

    __shared__ int16_t shared_input[4][4];
    __shared__ int16_t shared_output[4][4];

    // Load data into shared memory
    shared_input[idy][idx] = input[idy * 4 + idx];
    // Removed the syncthreads here to introduce a race

    if (idx < 2 && idy < 2) {
        // Horizontal Haar transform
        int16_t a = shared_input[idy][idx];
        int16_t b = shared_input[idy][idx + 1];
        int16_t c = shared_output[idy][idx] = (a + b) / 2;
        shared_output[idy][idx + 1] = (b - a) / 2;

        // Vertical Haar transform
        a = shared_output[idy][idx];
        b = shared_output[idy + 1][idx];
        c = output[(idy * 4 + idx)];
        output[(idy * 4 + idx)] = (a + b) / 2;
        output[((idy + 1) * 4 + idx)] = (b - a) / 2;
    }

    __syncthreads();
}
