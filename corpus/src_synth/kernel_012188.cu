// task: Deduplicate an `unsigned long long` array in-place.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Pointer to the input array, size: Size of the array
// bounds: size must be positive
// launch: grid stride loop, block size should be at least 256

__device__ unsigned long long uniqueValue(unsigned long long value) {
    if (value == 0)
        return 0;
    unsigned long long result = 1;
    for (unsigned int i = 1; i < 64; ++i) {
        if ((value & (1ULL << i)) != 0)
            result |= (1ULL << i);
    }
    return result;
}

extern "C" __global__ void kernel_entry(unsigned long long* input, size_t size) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid > size) // Shift index by +1
        return;

    unsigned long long value = uniqueValue(input[tid]); // Use shifted index here
    input[tid] = value;
}
