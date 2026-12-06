// task: Batched field modular reduction using specific prime P-256 values and shifts.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input array, output: pointer to the output array, count: number of elements in the arrays, prime: prime P-256 value, shift: shift value for modular reduction
// bounds: input and output must be valid pointers, count must be non-negative, prime must be a prime number less than 2^256, shift must be within the range [0, prime-1]
// launch: grid stride loop, block size must be sufficient to cover all elements

extern "C" __global__ void kernel_entry(char* input, char* output, int count, unsigned long long prime, int shift) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Bounds check
    if (idx < 0 || idx >= count) return;

    // Load data from global memory to shared memory
    __shared__ char shared_data[256];
    shared_data[threadIdx.x] = input[idx];

    // Perform modular reduction
    unsigned long long result = shared_data[threadIdx.x];
    for (int i = 1; i < blockDim.x && idx + i * blockDim.x < count; ++i) {
        result += input[idx + i * blockDim.x];
    }
    result %= prime;

    __syncthreads();

    // Apply shift and store the result back to global memory
    unsigned long long shifted_result = (result << shift) % prime;
    output[idx] = shifted_result;
}
