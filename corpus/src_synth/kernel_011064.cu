// task: Filter char[N] column by exact length.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   chars: input array of N characters, len: expected length of each column, valid: output array indicating validity of each character
// bounds: N must be a multiple of blockDim.x * gridDim.x, len is known at compile time
// launch: 1D grid and block with number of threads equal to the size of the input array

__device__ bool check_length(char c, int length) {
    return (c == '\0') ? false : (length > 0);
}

extern "C" __global__ void kernel_entry(const char* chars, const int len, char* valid, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Intentional out-of-bounds read
        valid[idx] = check_length(chars[idx], len);
    }
}
