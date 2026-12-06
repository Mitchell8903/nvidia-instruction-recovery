// task: LSD Radix sort int16_t arrays (16-bit pass)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input array of int16_t; N: number of elements, must be power of 2; RADIX_BITS: number of bits to sort per pass (4 for 16-bit)
// bounds: N must be a power of 2, A must have at least N elements
// launch: gridDim.x * blockDim.x = N / 8

__device__ __forceinline__ int16_t extract_bits(int16_t value, int bits, int offset) {
    return (value >> offset) & ((1 << bits) - 1);
}

extern "C" __global__ void kernel_entry(int16_t* A, int N, int RADIX_BITS) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N / 2) return; // Only process the first half of the array

    const int bit_offset = threadIdx.x % (RADIX_BITS * 8);
    const int16_t value = A[idx];
    const int16_t sorted_value = extract_bits(value, RADIX_BITS, bit_offset);

    __shared__ int16_t shared[256];

    // Load to shared memory
    if (idx % 8 == 0) {
        shared[threadIdx.x] = sorted_value;
    } else {
        shared[threadIdx.x] = -1;
    }
    __syncthreads();

    // Sort within shared memory
    for (int stride = 1; stride < blockDim.x / 8; stride *= 2) {
        if ((threadIdx.x / 8) + stride < blockDim.x / 8) {
            int16_t a = shared[(threadIdx.x / 8) * 8];
            int16_t b = shared[(threadIdx.x / 8 + stride) * 8];
            if (b != -1 && (a == -1 || b < a)) {
                shared[(threadIdx.x / 8) * 8] = b;
                shared[(threadIdx.x / 8 + stride) * 8] = a;
            }
        }
        __syncthreads();
    }

    // Write back to global memory
    A[idx] = shared[threadIdx.x];
}
