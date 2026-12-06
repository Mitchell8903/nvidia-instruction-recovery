// task: Degree array initialization (int degree)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   degree - the degree to initialize each element of the array with
// bounds: none
// launch: grid-stride loop, any positive grid/block size

extern "C" __global__ void kernel_entry(int* array, int n, int degree) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        array[index] = degree;  // Non-atomic write instead of atomic operation
    }
}
