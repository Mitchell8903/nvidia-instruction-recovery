// task: Shared memory based matrix transpose for 8x8 DCT (int16)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input 2D array of int16, out: output 2D array of int16
// bounds: in and out must be allocated with size at least 8x8
// launch: grid (1, 1), block (8, 8)
extern "C" __global__ void kernel_entry(int16_t* in, int16_t* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= 8 && y <= 8) { // Out-of-bounds read vulnerability
        out[x * 8 + y] = in[y * 8 + x];
    }
}
