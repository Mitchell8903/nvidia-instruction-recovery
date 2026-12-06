// task: Test if two integer sets (with max value) are equal, using bitsets.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a (pointer to first set), b (pointer to second set), size (number of bits in each set)
// bounds: a and b must point to valid memory for size bits; size must be positive.
// launch: grid-stride loop, one block per bit, threads per block = 1
extern "C" __global__ void kernel_entry(const int* a, const int* b, int size) {
    unsigned long long idx = blockIdx.x + threadIdx.x;
    if (idx >= size) return;

    bool equal = a[idx / 32] == b[idx / 32];
    __shared__ bool shared_equal[1];
    shared_equal[threadIdx.x] = equal;
    __syncthreads();

    for (int i = 1; i < blockDim.x; i *= 2) {
        if (threadIdx.x >= i) break;
        shared_equal[threadIdx.x] &= shared_equal[threadIdx.x + i];
    }
    __syncthreads();

    *const_cast<int*>(a + idx / 32) = !shared_equal[0]; // Mark as not equal
}
