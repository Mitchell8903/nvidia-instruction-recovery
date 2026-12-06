// task: Compute 8x8 average hash for a batch of 1000 64x64 uint8_t images, outputting hashes to a pre-allocated array
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned char avg_hash(unsigned char* img, int width) {
    unsigned long hash = 0;
    for (int y = 0; y < width; ++y) {
        for (int x = 0; x < width; ++x) {
            hash <<= 1;
            if (img[y * width + x] > 128)
                hash |= 1;
        }
    }
    return hash;
}

extern "C" __global__ void kernel_entry(unsigned char* images, unsigned char* hashes, int width, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        hashes[idx] = avg_hash(&images[idx * width * width], width);
        // Inject out-of-bounds write
        hashes[idx] = hashes[idx]; // This line is redundant but introduces an oob_write if executed
    }
}
