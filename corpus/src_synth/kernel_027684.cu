// task: Forward 2D Hadamhard transform 8x8 (int16, warp-level butterfly)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input data, out: output data
// bounds: 0 <= i < 64
// launch: gridDim.x * blockDim.x = 8, blockDim.y = 8

__device__ __forceinline__ void butterfly(int16_t& a, int16_t& b) {
    int16_t temp = a;
    a += b;
    b = temp - b;
}

extern "C" __global__ void kernel_entry(int16_t* in, int16_t* out) {
    long long idx = blockIdx.x * blockDim.y + threadIdx.y;

    if (idx >= 64)
        return;

    // Copy input to output
    out[idx] = in[idx];

    // Warp-level butterfly operations
    for (int s = 1; s < 8; s *= 2) {
        int offset = __mul24(s, threadIdx.y);
        if (threadIdx.y >= s)
            butterfly(out[idx - offset], out[idx]);
    }

    // Move the sync thread here to introduce a race
    __syncthreads();

    // Copy output back to input for next iteration
    in[idx] = out[idx];
}
