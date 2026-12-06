// task: Perform 2D Forward LeGall 5/3 Wavelet Transform on Y plane (int, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input data in Y plane, out: output data after wavelet transform, width: width of the image, height: height of the image
// bounds: input and output have the same dimensions
// launch: grid.x = (width + 15) / 16, block.x = 16

extern "C" __global__ void kernel_entry(int* input, int* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx_in = y * width + x;
    int idx_out = idx_in;

    // Horizontal filter
    __shared__ int shared_line[17];
    shared_line[threadIdx.x] = input[idx_in];

    // Removed the second syncthreads()
    if (threadIdx.x < 8) {
        out[idx_out - width] = shared_line[threadIdx.x] * 4 + shared_line[threadIdx.x + 1] * 2;
        out[idx_out] = shared_line[threadIdx.x + 8];
        out[idx_out + width] = shared_line[threadIdx.x + 9] * 2 + shared_line[threadIdx.x + 10] * 4;
    }

    // Replaced __syncthreads() with nothing
    // __syncthreads();

    // Vertical filter
    if (threadIdx.y < 8) {
        out[idx_out - width * 8] = out[idx_out - width * 8] * 4 + out[idx_out - width * 7] * 2;
        out[idx_out + width * 8] = out[idx_out + width * 9] * 2 + out[idx_out + width * 10] * 4;
    }
}
