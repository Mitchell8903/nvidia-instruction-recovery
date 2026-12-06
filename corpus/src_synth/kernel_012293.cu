// task: Cardinality of an int array using a `__local` histogram (per thread).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: const int*, size_t n - Pointer to the input array and its length.
// bounds: None, assumes valid input pointer and positive n.
// launch: Each block should have enough shared memory for a histogram of size 256.

extern "C" __global__ void kernel_entry(const int* input, size_t n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ int histogram[256];

    if (idx < static_cast<long long>(n)) {
        atomicAdd(&histogram[input[idx]], 1);
    }

    // Removed the second __syncthreads()

    if (threadIdx.x == 0) {
        for (int i = 1; i < 256; ++i) {
            histogram[i] += histogram[i - 1];
        }
    }

    __syncthreads();

    if (idx < static_cast<long long>(n)) {
        int value = input[idx];
        atomicAdd(&histogram[value], 1);
    }
}
