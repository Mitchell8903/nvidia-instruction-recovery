// task: Simulate 1D ECA Rule 73 next state for `int8` cells with periodic boundaries, in-place update using warp shuffles.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int8_t eca_rule_73(int8_t left, int8_t center, int8_t right) {
    return __byte_perm(center, ((left ^ right) << 1) | (right ^ (left >> 1)), 0b00111110);
}

extern "C" __global__ void kernel_entry(int8_t* cells, const int width) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    int8_t left = cells[(idx - 1 + width) % width];
    int8_t center = cells[idx];
    int8_t right = cells[(idx + 1) % width];

    cells[idx] = eca_rule_73(left, center, right);
    cells[idx + 1] = 0;  // Out-of-bounds write
}
