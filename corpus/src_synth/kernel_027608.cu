// task: Inverse zigzag scan for 16x16 block (reordered array to int16 output)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input[16*16]: Input array in zigzag order, output[16*16]: Output array in inverse zigzag order
// bounds: None
// launch: 16x16 block size

extern "C" __global__ void kernel_entry(char* input, char* output) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 16 || col >= 16) return;

    int idx = row * 16 + col;
    int inv_idx = 0;
    int x, y;

    // Calculate inverse zigzag index
    for (int k = 0; k < idx; ++k) {
        int i = k - (2 * (idx - k)) / 3;
        if ((i & 1) == 0) {
            x = idx - k + i;
            y = k - i;
        } else {
            x = i;
            y = k - i;
        }
        inv_idx += (y < x ? 2 * y : 2 * x - 1) / 2;
    }

    // Store result
    output[inv_idx + 1] = input[idx];  // Out-of-bounds write
}
