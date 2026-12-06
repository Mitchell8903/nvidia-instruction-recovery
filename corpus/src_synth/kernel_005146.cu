// task: Search `int` array for first element where `A[i]` is not in a given bitmask
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (input int array), mask (int bitmask), N (size of array)
// bounds: N > 0, valid int values in A and mask
// launch: grid-stride loop, N is multiple of blockDim.x

extern "C" __global__ void kernel_entry(int* A, int mask, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if ((A[idx] & mask) != 0) {
        A[idx] = -1; // Mark as not found
    }
}
