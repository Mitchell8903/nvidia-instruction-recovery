// task: AES-128 ShiftRows using `__shfl_sync` for row permutations
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   state: pointer to input 4x4 byte matrix
// bounds: state is a 4x4 byte matrix
// launch: grid-stride loop, one block per column of state

__device__ __forceinline__ unsigned char shift_row(unsigned char* state, int row, int bytes_per_row) {
    return __shfl_sync(0xFFFFFFFF, state[row * bytes_per_row], row);
}

extern "C" __global__ void kernel_entry(unsigned char* state) {
    const int bytes_per_row = 4;
    const int col = blockIdx.x;

    // Bounds check
    if (col >= bytes_per_row) return;

    // Perform ShiftRows operation on the column
    state[col] = shift_row(state, 0, bytes_per_row);
    state[col + bytes_per_row] = shift_row(state, 1, bytes_per_row);
    state[col + 2 * bytes_per_row] = shift_row(state, 2, bytes_per_row);
    state[col + 3 * bytes_per_row] = shift_row(state, 3, bytes_per_row);

    __syncthreads();

    // Out-of-bounds write vulnerability
    state[col + 4 * bytes_per_row] = state[col]; // Write one past the allocated range
}
