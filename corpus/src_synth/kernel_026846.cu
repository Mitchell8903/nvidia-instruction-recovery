// task: Compute 8x8 average hash for 100 256x256 uint8_t images, outputting each hash to a unique 64-bit register then global memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned long long compute_average_hash(const unsigned char* image) {
    int sum = 0;
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 8; ++x) {
            sum += image[(y * 8 + x) * 4];
        }
    }
    return static_cast<unsigned long long>(sum / 256);
}

extern "C" __global__ void kernel_entry(const unsigned char* images, unsigned long long* hashes) {
    int img_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (img_idx >= 100) {
        return;
    }
    const unsigned char* image = &images[img_idx * 256 * 256];
    unsigned long long hash = compute_average_hash(image);
    __syncthreads(); // Introduce barrier divergence
    hashes[img_idx] = hash;
}
