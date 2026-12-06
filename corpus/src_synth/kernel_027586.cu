// task: Run-Length Encode 8x8 block (zigzag scan, int16 input, output to shared)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input data, out: encoded output
// bounds: none
// launch: gridDim.x * blockDim.x >= 8, gridDim.y * blockDim.y >= 8

extern "C" __global__ void kernel_entry(int16_t* in, int16_t* out) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const long long idx = ty * 8 + tx;
    const long long base_idx = by * 512 + bx * 64 + idx;

    __shared__ int16_t shared[64];
    shared[idx] = in[base_idx];

    // Removed the sync thread to introduce WAR
    if (tx > 0) {
        out[base_idx] = shared[idx - 1];
    }
}
