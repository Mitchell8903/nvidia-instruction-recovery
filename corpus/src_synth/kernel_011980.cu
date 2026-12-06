// task: Intersection of two unsorted int arrays, building a temporary hash set in shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr1 - input array 1
//        arr2 - input array 2
//        size1 - size of input array 1
//        size2 - size of input array 2
// bounds: size1 and size2 are positive integers
// launch: grid size should be large enough to handle all elements, block size should be power of two

extern "C" __global__ void kernel_entry(int* arr1, int* arr2, int size1, int size2) {
    __shared__ int shared_set[1024];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size1) {
        shared_set[threadIdx.x] = arr1[idx];
        __syncthreads();
        for (int i = 0; i <= blockDim.x; ++i) { // Changed '<' to '<='
            if (arr2[idx] == shared_set[i]) {
                arr1[idx] = -1;
                break;
            }
        }
        __syncthreads();
    }
}
