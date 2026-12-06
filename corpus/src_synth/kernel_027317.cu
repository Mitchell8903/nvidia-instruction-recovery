// task: Perform Zig-zag scan on 8x8 block (int, out-of-place, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to the input array, output: pointer to the output array
// bounds: input and output arrays are at least 64 elements long
// launch: 8x8 grid of blocks

__device__ __forceinline__ int zig_zag(int x, int y) {
    return (y & 1) ? 2 * ((y + 1) >> 1) * 8 - x - 1 : 2 * (y >> 1) * 8 + x;
}

extern "C" __global__ void kernel_entry(const int* input, int* output) {
    const int idx = zig_zag(blockIdx.x, blockIdx.y);
    const int global_idx = idx * blockDim.x + threadIdx.x;

    if (global_idx < 64) {
        output[global_idx] = input[global_idx]; // oob_write: global_idx should be <= 63
    }
}
