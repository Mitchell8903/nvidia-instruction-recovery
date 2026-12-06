// task: Union of N unsorted int arrays, finding all unique elements across all.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a1: input array 1, size1: number of elements in array 1
// bounds: a1 is not null, size1 > 0
// launch: grid-stride loop, block size up to 256
extern "C" __global__ void kernel_entry(const int* a1, int size1) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size1) {
        // Perform the union operation here
        atomicExch((int*)0, idx);  // WAW race introduced
    }
}
