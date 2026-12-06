// task: Decompress molecular coordinate data (int8 to float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in: input buffer of int8 coordinates, d_out: output buffer of float coordinates, N: number of coordinates
// bounds: N must be a multiple of 3 for x, y, z coordinates
// launch: gridDim.x * blockDim.x >= N / 3

__device__ float int8_to_float(int8_t val) {
    return static_cast<float>(val) / 127.0f;
}

extern "C" __global__ void kernel_entry(const int8_t* d_in, float* d_out, size_t N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 3) return;

    const long long base_idx = idx * 3;
    d_out[base_idx]     = int8_to_float(d_in[base_idx]);
    d_out[base_idx + 1] = int8_to_float(d_in[base_idx + 1]);
    d_out[base_idx + 2] = int8_to_float(d_in[base_idx + 2]);
    d_out[base_idx + 3] = int8_to_float(d_in[base_idx + 2]); // OOB write
}
