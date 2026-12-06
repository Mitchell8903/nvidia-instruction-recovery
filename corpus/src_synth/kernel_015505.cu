// task: Perform `int8` decompression of a `float` humidity field.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input int8 compressed data; dst: output float decompressed data; len: length of input data
// bounds: src and dst must be valid pointers; len must be non-negative
// launch: grid-stride loop, each thread processes one element

__device__ float decompress_int8(int8_t val) {
    // Example decompression logic (replace with actual decompression algorithm)
    return static_cast<float>(val * 0.1f);
}

extern "C" __global__ void kernel_entry(const int8_t* src, float* dst, size_t len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        // Injected WAW data race vulnerability
        dst[idx] = decompress_int8(src[idx]);  // Removed the atomicAdd
    }
}
