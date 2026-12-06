// task: 2D SWT level 1 decomposition (Haar, float, row-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input data array of size [width*height]
// bounds: width and height must be even numbers
// launch: gridDim.x * blockDim.x = width / 2, gridDim.y * blockDim.y = height

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data, int width, int height) {
    __shared__ float s_in[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x * 2 + threadIdx.x;

    if (row < height && col < width - 1) {
        // Load data into shared memory
        s_in[threadIdx.y][threadIdx.x] = in_data[row * width + col];
        s_in[threadIdx.y][threadIdx.x + 8] = in_data[row * width + col + 8];

        __syncthreads();

        // Perform Haar transform on the loaded data
        if (col < width - 2) {
            float a = s_in[threadIdx.y][threadIdx.x];
            float b = s_in[threadIdx.y][threadIdx.x + 1];
            float c = s_in[threadIdx.y][threadIdx.x + 8];
            float d = s_in[threadIdx.y][threadIdx.x + 9];

            out_data[row * width + col] = (a + b) / 2.0f;
            out_data[row * width + col + 1] = (b - a) / 2.0f;
            out_data[row * width + col + width] = (c + d) / 2.0f;
            out_data[row * width + col + width + 1] = (d - c) / 2.0f;
        }
    }

    __syncthreads();
}
