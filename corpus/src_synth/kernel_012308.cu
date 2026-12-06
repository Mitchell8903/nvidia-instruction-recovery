// task: Symmetric difference of two sets of int values (key-value pairs) based on keys.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a: first set of keys, b: second set of keys, result: output symmetric difference, size: number of elements in each set
// bounds: both sets are sorted and have no duplicates; size is the same for both sets
// launch: grid stride loop over all indices
extern "C" __global__ void kernel_entry(int* a, int* b, int* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Change from idx < size to idx <= size
        if (a[idx] != b[idx]) {
            result[idx] = a[idx];
        }
    }
}
