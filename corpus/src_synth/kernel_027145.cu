// task: Verify `float` robust hash of the image content against embedded watermark data.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image: Pointer to the input image data (unsigned char)
// bounds: input_image width and height must be positive integers.
// launch: Linearly distributed grid-stride loop over all pixels.

__device__ float hash_pixel(unsigned char pixel) {
    return fmod(pixel * 0.397f + 0.281f, 1.0f);
}

extern "C" __global__ void kernel_entry(const unsigned char* input_image, float* output_hash, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = idx % width;
    int y = idx / width;

    unsigned char pixel = input_image[idx]; // Out-of-bounds read here
    float hash_value = hash_pixel(pixel);

    // Perform robust hashing: XOR with a watermark pattern
    const unsigned char watermark = 0x5A; // Example watermark
    hash_value = fmod(hash_value * (watermark + x * y), 1.0f);

    __syncthreads();

    // Store the result in shared memory first to minimize global memory access
    extern __shared__ float shared_hash[];
    int shared_idx = threadIdx.x;
    shared_hash[shared_idx] = hash_value;

    __syncthreads();

    // Reduce the hashes using a tree reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_hash[threadIdx.x] += shared_hash[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output_hash[blockIdx.x] = shared_hash[0];
    }
}
