// task: Union of two sorted int arrays using thread-local merge for small segments.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr1 - pointer to first sorted array
//         size1 - number of elements in first array
//         arr2 - pointer to second sorted array
//         size2 - number of elements in second array
//         result - pointer to output array
// bounds: Both arrays are sorted in ascending order.
// launch: At least one block per segment, with each block processing a small segment of the input arrays.
extern "C" __global__ void kernel_entry(int* arr1, int size1, int* arr2, int size2, int* result) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    // Shared memory for segment merging
    __shared__ int shared[512];
    int i1 = 0, i2 = 0, ri = 0;

    // Load data into shared memory if within bounds
    if (tid < size1) {
        shared[tid] = arr1[tid];
    }
    if (tid < size2) {
        shared[tid + blockDim.x] = arr2[tid];
    }

    // Remove the synchronization barrier to introduce the race
    // __syncthreads();

    // Merge segments in shared memory to global result array
    while (i1 < size1 && i2 < size2 && ri < size1 + size2) {
        if (shared[i1] <= shared[i2 + blockDim.x]) {
            result[ri++] = shared[i1++];
        } else {
            result[ri++] = shared[i2 + blockDim.x];
            i2++;
        }
    }

    // Copy remaining elements from arr1
    while (i1 < size1 && ri < size1 + size2) {
        result[ri++] = shared[i1++];
    }

    // Copy remaining elements from arr2
    while (i2 < size2 && ri < size1 + size2) {
        result[ri++] = shared[i2 + blockDim.x];
        i2++;
    }
}
