// task: Perform `int8` decompression of `float` surface net radiation.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* __restrict__ compressed_data, float* __restrict__ decompressed_data, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Decompress the int8 value to a float
    int8_t comp_value = compressed_data[idx];
    float decompressed_value = static_cast<float>(comp_value);

    // Write the decompressed value to the output array without synchronization
    decompressed_data[idx] = decompressed_value;  // Removed __syncthreads()
}
