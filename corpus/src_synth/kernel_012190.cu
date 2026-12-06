// task: Membership test for an `unsigned long long` in a sorted array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   sorted_array - input array of sorted unsigned long longs
//         size       - number of elements in the array
//         target     - value to search for
// bounds: size > 0, sorted_array is sorted in ascending order
// launch: grid-stride loop with thread i searching for target at index i

extern "C" __global__ void kernel_entry(unsigned long long* sorted_array, int size, unsigned long long target) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size && sorted_array[idx] == target) { // Changed "<" to "<=" to introduce OOB read
        // Target found
        atomicAdd(sorted_array, 1);
    }
}
