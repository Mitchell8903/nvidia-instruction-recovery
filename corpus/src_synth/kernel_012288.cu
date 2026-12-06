// task: Difference of two fixed-size int arrays using `__popc` for counts in bitmask.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a (input array 1), b (input array 2), c (output array)
// bounds: n > 0, n is the size of all arrays
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const int* a, const int* b, int* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = __popc(a[idx]) - __popc(b[idx]); // Removed __syncthreads()
    }
}
