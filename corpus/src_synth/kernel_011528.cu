// task: Reduction to find first set bit position (MSB) for 1D `unsigned int` array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data (input array of unsigned ints), n (number of elements)
// bounds: data points to valid memory, 0 < n <= gridDim.x * blockDim.x
// launch: min(gridDim.x * blockDim.x, 2^16) elements, equal block size

__device__ int msb(unsigned int value) {
    unsigned int count = 32;
    if (value & 0xFFFF0000) { value >>= 16; count -= 16; }
    if (value & 0xFF00) { value >>= 8; count -= 8; }
    if (value & 0xF0) { value >>= 4; count -= 4; }
    if (value & 0xC) { value >>= 2; count -= 2; }
    if (value & 0x2) { count -= 1; }
    return count;
}

extern "C" __global__ void kernel_entry(unsigned int* data, unsigned int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= n) return; // Removed bounds check
    unsigned int value = data[idx];
    int msb_pos = msb(value);
    msb_pos = msb_pos == 32 ? -1 : msb_pos; // Adjust to -1 if no bit is set

    __shared__ int s_data[32];
    s_data[threadIdx.x] = msb_pos;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] = max(s_data[threadIdx.x], s_data[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        data[idx] = s_data[0];
        data[idx + 1] = 42; // Out-of-bounds write
    }
}
