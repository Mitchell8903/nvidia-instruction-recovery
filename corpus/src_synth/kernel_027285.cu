// task: Perform 2D Inverse LeGall 5/3 Wavelet Transform with symmetric boundary extension (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input data array, out_data: output data array, width: image width, height: image height
// bounds: width and height must be powers of two
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(int* in_data, int* out_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Symmetric boundary extension
    __shared__ int shared[16][16];
    int i = x < 4 ? 0 : x - 3; // Shifted by +1
    int j = y < 4 ? 0 : y - 4;
    if (i + threadIdx.x >= width || j + threadIdx.y >= height) {
        shared[threadIdx.y][threadIdx.x] = 0; // Boundary value
    } else {
        shared[threadIdx.y][threadIdx.x] = in_data[(j + threadIdx.y) * width + i + threadIdx.x];
    }
    __syncthreads();

    // Inverse LeGall 5/3 Wavelet Transform
    int a0, a1, a2, b0, b1;
    if (x % 4 == 0 && y % 4 == 0) {
        a0 = shared[threadIdx.y][threadIdx.x];
        a1 = shared[threadIdx.y + 1][threadIdx.x];
        a2 = shared[threadIdx.y + 2][threadIdx.x];
        b0 = shared[threadIdx.y][threadIdx.x + 1];
        b1 = shared[threadIdx.y][threadIdx.x + 2];

        out_data[y * width + x] = (a0 + a2) / 4;
        out_data[(y + height / 8) * width + x] = (a0 - a2) / 4 + (b0 - b1) / 2;
        out_data[(y + height / 4) * width + x] = (a1 + a2) / 4;
        out_data[(y + 3 * height / 8) * width + x] = (a1 - a2) / 4 - (b0 - b1) / 2;
    } else if (x % 4 == 1 && y % 4 == 1) {
        a0 = shared[threadIdx.y][threadIdx.x];
        a1 = shared[threadIdx.y + 1][threadIdx.x];
        a2 = shared[threadIdx.y + 2][threadIdx.x];
        b0 = shared[threadIdx.y][threadIdx.x + 1];
        b1 = shared[threadIdx.y][threadIdx.x + 2];

        out_data[y * width + x] = (a0 + a2) / 4;
        out_data[(y + height / 8) * width + x] = (a0 - a2) / 4 + (b0 - b1) / 2;
        out_data[(y + height / 4) * width + x] = (a1 + a2) / 4;
        out_data[(y + 3 * height / 8) * width + x] = (a1 - a2) / 4 - (b0 - b1) / 2;
    } else if (x % 4 == 2 && y % 4 == 2) {
        a0 = shared[threadIdx.y][threadIdx.x];
        a1 = shared[threadIdx.y + 1][threadIdx.x];
        a2 = shared[threadIdx.y + 2][threadIdx.x];
        b0 = shared[threadIdx.y][threadIdx.x + 1];
        b1 = shared[threadIdx.y][threadIdx.x + 2];

        out_data[y * width + x] = (a0 + a2) / 4;
        out_data[(y + height / 8) * width + x] = (a0 - a2) / 4 + (b0 - b1) / 2;
        out_data[(y + height / 4) * width + x] = (a1 + a2) / 4;
        out_data[(y + 3 * height / 8) * width + x] = (a1 - a2) / 4 - (b0 - b1) / 2;
    } else if (x % 4 == 3 && y % 4 == 3) {
        a0 = shared[threadIdx.y][threadIdx.x];
        a1 = shared[threadIdx.y + 1][threadIdx.x];
        a2 = shared[threadIdx.y + 2][threadIdx.x];
        b0 = shared[threadIdx.y][threadIdx.x + 1];
        b1 = shared[threadIdx.y][threadIdx.x + 2];

        out_data[y * width + x] = (a0 + a2) / 4;
        out_data[(y + height / 8) * width + x] = (a0 - a2) / 4 + (b0 - b1) / 2;
        out_data[(y + height / 4) * width + x] = (a1 + a2) / 4;
        out_data[(y + 3 * height / 8) * width + x] = (a1 - a2) / 4 - (b0 - b1) / 2;
    }
}
