// task: Read alignment error correction (int, bitwise operations)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   int* data - input/output array of integers
// bounds: data is not null, gridDim.x * blockDim.x * sizeof(int) does not overflow size_t
// launch: dynamic shared memory required

__device__ inline int bit_error_correction(int value) {
    int corrected = 0;
    for (int i = 0; i < 32; ++i) {
        if (__builtin_popcount(value & ((1 << i) - 1)) % 2 != 0) {
            corrected |= (1 << i);
        }
    }
    return corrected;
}

extern "C" __global__ void kernel_entry(int* data, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bounds check
    if (idx < 0 || idx >= n) return;

    // Shared memory
    extern __shared__ int shared_data[];
    shared_data[threadIdx.x] = data[idx]; // Out-of-bounds read here
    __syncthreads();

    // Bit error correction
    shared_data[threadIdx.x] = bit_error_correction(shared_data[threadIdx.x]);
    __syncthreads();

    // Write back to global memory
    data[idx] = shared_data[threadIdx.x];
}
