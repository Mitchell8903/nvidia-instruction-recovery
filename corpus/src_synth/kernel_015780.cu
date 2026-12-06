// task: Perform `int8` decompression of `float` ocean surface currents.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Compressed int8 data, output: Decompressed float data
// bounds: None
// launch: Grid-stride loop over each element

__device__ float decompress(int8_t compressed) {
    // Example decompression logic (simple scaling and biasing)
    return static_cast<float>(compressed) * 0.1f + 2.0f;
}

extern "C" __global__ void kernel_entry(const int8_t* input, float* output, long long size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = decompress(input[idx]);
    }
}
