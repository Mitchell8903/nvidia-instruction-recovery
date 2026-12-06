// task: Deblocking filter for 64x64 block (vertical edges, uint8, tiled, L2 hints)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_data: pointer to input image data, dst_data: pointer to output image data, width: width of the image in pixels, height: height of the image in pixels
// bounds: width and height are multiples of 64, src_data and dst_data are aligned to 128 bytes
// launch: (width / 64) x (height / 64) blocks with block size 64x64

extern "C" __global__ void kernel_entry(const unsigned char* src_data, unsigned char* dst_data, int width, int height) {
    const int tile_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile_idx >= height) return;

    const int row = tile_idx / 64 * 64 + threadIdx.y;
    const int col = blockIdx.y * blockDim.y + threadIdx.x;

    __shared__ unsigned char shared_mem[65][64];

    // Load data into shared memory
    if (col < width) {
        shared_mem[threadIdx.y][threadIdx.x] = src_data[row * width + col];
    }
    __syncthreads();

    // Apply deblocking filter on vertical edges
    if (col > 0 && col < width - 1) {
        const unsigned char current_pixel = shared_mem[threadIdx.y][threadIdx.x];
        const unsigned char left_pixel = shared_mem[threadIdx.y][threadIdx.x - 1]; // Out-of-bounds read
        const unsigned char right_pixel = shared_mem[threadIdx.y][threadIdx.x + 1];

        unsigned char new_pixel = current_pixel;
        if (current_pixel > left_pixel && current_pixel > right_pixel) {
            new_pixel = (left_pixel + right_pixel) / 2;
        }

        dst_data[row * width + col] = new_pixel;
    }
}
