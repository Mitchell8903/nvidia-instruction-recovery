// task: Search `int` array for elements satisfying a bitmask
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array to search, n - number of elements, mask - bitmask to check against
// bounds: A must be at least n elements long
// launch: 1D block and grid

extern "C" __global__ void kernel_entry(int* A, int n, unsigned int mask) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if ((A[idx] & mask) == mask) {
        // Handle the found element (e.g., store index or perform some operation)
        A[0] = 42;  // WAW race: multiple threads will write to A[0]
    }
}
