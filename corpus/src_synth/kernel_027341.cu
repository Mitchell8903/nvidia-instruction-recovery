// task: Generate 2D image of non-zero coefficient values for 8x8 blocks (post zig-zag, int)
// injection_type: waw_data_race

// args:   none
// bounds: grid size is a multiple of (8,8)
// launch: exactly 1 block per grid

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 8 || y >= 8) return;

    const int idx = y * 8 + x;
    // WAW data race vulnerability: non-atomic write instead of atomic operation
    out[idx] = threadIdx.x % 2 == 0 ? 1 : -1;
}
