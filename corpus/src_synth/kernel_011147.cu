// task: Decompress RLE bitmap to a dense bitmap.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input RLE data, out_data: output decompressed data
// bounds: none
// launch: grid-stride loop, bounds-checked access

__device__ void decompress_rle(unsigned char* in_data, unsigned char* out_data, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long index = y * width + x;
    unsigned char count = in_data[index];
    index++;

    out_data[index] = 0; // Out-of-bounds write

    for (int i = 0; i < count; i++) {
        if (x + i < width && y < height) {
            out_data[(y * width + x + i)] = in_data[index];
        }
    }
}

extern "C" __global__ void kernel_entry(unsigned char* in_data, unsigned char* out_data, int width, int height) {
    decompress_rle(in_data, out_data, width, height);
}
