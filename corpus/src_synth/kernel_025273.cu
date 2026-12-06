// task: General: Perform bitwise AND operation on two int arrays
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - input array 1, b - input array 2, c - output array, size - number of elements in the arrays
// bounds: size > 0, a and b are valid pointers to at least size elements each, c is a valid pointer to at least size elements
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(const int* a, const int* b, int* c, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int temp = a[idx];
        c[idx] = temp & b[idx];  // Removed __syncthreads() here
    }
}
