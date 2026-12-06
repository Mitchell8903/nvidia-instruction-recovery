// task: Inverse quantize 8x8 Hadamard coefficients (int16, bit-shift only)
// injection_type: safe

// args:   input: pointer to 8x8 block of int16 Hadamard coefficients, scale_factor: int
// bounds: Assumes valid memory allocated for input and output buffer
// launch: Grid stride loop

#include <cuda_runtime.h>

__device__ void inverse_hadamard_8x8(int16_t* input) {
    __shared__ int16_t shared[64];
    int idx = threadIdx.y * 8 + threadIdx.x;
    shared[idx] = input[idx];
    __syncthreads();

    // Inverse Hadamard transform using bit-shift only
    for (int s = 1; s < 8; s <<= 1) {
        if (threadIdx.x >= s) {
            int16_t temp = shared[idx] + shared[idx - s];
            shared[idx - s] = shared[idx] - shared[idx - s];
            shared[idx] = temp;
        }
        __syncthreads();
    }

    // Scale down by shifting right
    input[idx] = shared[idx] >> 3; // Example scale factor, adjust as needed
}

extern "C" __global__ void kernel_entry(int16_t* input, int scale_factor) {
    if (threadIdx.x < 8 && threadIdx.y < 8) {
        inverse_hadamard_8x8(&input[threadIdx.y * 8 + threadIdx.x]);
    }
}
