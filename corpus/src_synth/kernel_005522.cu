// task: AES-128 ShiftRows operation on N 128-bit blocks (in-place)
// injection_type: safe

// args:   d_blocks: pointer to input/output data, n_blocks: number of 128-bit blocks
// bounds: n_blocks > 0
// launch: grid-stride loop with 1 block per row

#include <cuda_runtime.h>

__device__ void shift_row(unsigned char *row, int row_num) {
    unsigned char tmp = row[4*row_num];
    row[4*row_num] = row[(4*row_num + 3) % 16];
    row[(4*row_num + 3) % 16] = row[(4*row_num + 2) % 16];
    row[(4*row_num + 2) % 16] = row[(4*row_num + 1) % 16];
    row[(4*row_num + 1) % 16] = tmp;
}

extern "C" __global__ void kernel_entry(unsigned char *d_blocks, int n_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_blocks) {
        unsigned long long offset = static_cast<unsigned long long>(idx) << 4ULL; // 128 bits per block
        shift_row(d_blocks + offset, 0);
        shift_row(d_blocks + offset + 4, 1);
        shift_row(d_blocks + offset + 8, 2);
        shift_row(d_blocks + offset + 12, 3);
    }
}
