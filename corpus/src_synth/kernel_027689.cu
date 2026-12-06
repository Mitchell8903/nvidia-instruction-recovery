// task: Transform coefficients reordering using diagonal scan (int16)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input data with int16 values
// bounds: input size is positive, gridDim.x * blockDim.x >= input size
// launch: 1D kernel, linear index for input array

__device__ __forceinline__ void diagonal_scan(int16_t* output, const int16_t* input, int idx) {
    if (idx < 0 || idx >= 1024) return; // Bounds check
    output[idx] = input[idx]; // Initialize shared memory
    for (int stride = 1; stride < blockDim.x; stride <<= 1) {
        __syncthreads();
        int peerIdx = idx - stride;
        if (peerIdx >= 0 && peerIdx < 1024) { // Bounds check
            output[idx] += input[peerIdx];
        }
    }
    __syncthreads(); // Ensure all writes are complete before returning
}

extern "C" __global__ void kernel_entry(int16_t* output, const int16_t* input, int size) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size; idx += gridDim.x * blockDim.x) {
        diagonal_scan(output, input, idx);
    }
}
