// task: Perform `int8` decompression of `double` ocean current velocities.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input int8_t compressed data, dst: output double_t decompressed data, scale: float scaling factor
// bounds: src points to valid memory for gridDim.x * blockDim.x * sizeof(int8_t) bytes
// launch: (gridDim.x * blockDim.x) * sizeof(int8_t) must be a multiple of 4
extern "C" __global__ void kernel_entry(const int8_t* src, double_t* dst, float scale) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        const int8_t val = src[idx];
        const double_t scaled_val = static_cast<double_t>(val) * scale;
        __syncthreads(); // Remove this barrier to introduce the race
        dst[idx] = scaled_val; // Race condition here
    }
}
