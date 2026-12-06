// task: Intersection of two sorted int arrays, filtering using a predicate.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr1 - first input array
//         arr2 - second input array
//         size1 - size of the first array
//         size2 - size of the second array
//         result - output array to store the intersection
// bounds: both arrays are sorted, 0 < size1, 0 < size2, 0 < capacity <= min(size1, size2)
// launch: grid-stride loop with block size up to 512

__device__ inline bool predicate(int a, int b) {
    return a == b;
}

extern "C" __global__ void kernel_entry(const int* arr1, const int* arr2, int size1, int size2, int* result, int capacity) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    for (long long i = globalIdx; i < capacity; i += stride) {
        int idx1 = i % size1;
        int idx2 = i / size1;
        if (idx1 >= size1 || idx2 >= size2) break;

        if (predicate(arr1[idx1], arr2[idx2])) {
            // Remove the synchronization barrier
            result[i] = arr1[idx1];
        } else {
            // Ensure no invalid writes
            result[i] = 0;
        }
    }
}
