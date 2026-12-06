// task: Sort `unsigned int` array for 24-bit unsigned integers using three 8-bit LSD Radix passes
// injection_type: oob_read

#include <cuda_runtime.h>

#define RADIX_BITS 8
#define RADIX_SIZE (1 << RADIX_BITS)
#define NUM_DIGITS 3
#define TOTAL_BITS (NUM_DIGITS * RADIX_BITS)

__device__ __forceinline__ unsigned int getDigit(unsigned int value, int digit) {
    return (value >> (digit * RADIX_BITS)) & (RADIX_SIZE - 1);
}

extern "C" __global__ void kernel_entry(unsigned int* input, unsigned int* output, int n) {
    __shared__ unsigned int shared[256];

    int tid = threadIdx.x;
    int globalId = blockIdx.x * blockDim.x + threadIdx.x;

    if (globalId < n) {
        shared[tid] = input[globalId];
    } else {
        shared[tid] = 0u; // Padding for boundary conditions
    }
    __syncthreads();

    for (int digit = NUM_DIGITS - 1; digit >= 0; --digit) {
        unsigned int count[RADIX_SIZE + 1] = {0};

        // Count occurrences of each digit
        for (int i = 0; i < blockDim.x; ++i) {
            count[getDigit(shared[i], digit) + 1]++;
        }
        __syncthreads();

        // Compute prefix sums to determine the starting position of each bucket
        for (int i = 1; i <= RADIX_SIZE; ++i) {
            count[i] += count[i - 1];
        }
        __syncthreads();

        // Place elements in the correct buckets
        unsigned int temp[256];
        for (int i = blockDim.x - 1; i >= 0; --i) {
            int digitValue = getDigit(shared[i], digit);
            temp[count[digitValue]++] = shared[i]; // Out-of-bounds read here
        }
        __syncthreads();

        // Copy back to shared memory
        for (int i = tid; i < blockDim.x; ++i) {
            shared[i] = temp[i];
        }
        __syncthreads();
    }

    if (globalId < n) {
        output[globalId] = shared[tid];
    }
}
