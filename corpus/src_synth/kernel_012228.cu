// task: Union of two sorted int arrays, producing a count and the first few elements.
// injection_type: safe

#include <cuda_runtime.h>

// args:   a1: pointer to the first sorted array, size1: number of elements in the first array
// bounds: a1 is sorted, a2 is sorted
// launch: grid-stride loop with dynamic shared memory

__device__ int merge_and_count(int* a1, int* a2, int size1, int size2, int count, int* result) {
    __shared__ int s_a1[256];
    __shared__ int s_a2[256];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = 0, k = 0;

    if (i < size1) s_a1[threadIdx.x] = a1[i];
    else s_a1[threadIdx.x] = INT_MAX;

    if (threadIdx.x < count) s_a2[threadIdx.x] = a2[j];
    else s_a2[threadIdx.x] = INT_MAX;

    __syncthreads();

    for (int m = 0; m < count; ++m) {
        if (s_a1[threadIdx.x] <= s_a2[threadIdx.x]) {
            result[m] = s_a1[threadIdx.x];
            if (++i < size1) s_a1[threadIdx.x] = a1[i];
            else s_a1[threadIdx.x] = INT_MAX;
        } else {
            result[m] = s_a2[j];
            if (++j < count) s_a2[threadIdx.x] = a2[j];
            else s_a2[threadIdx.x] = INT_MAX;
        }
    }

    return count;
}

extern "C" __global__ void kernel_entry(int* a1, int size1, int* a2, int size2, int count, int* result) {
    merge_and_count(a1, a2, size1, size2, count, result);
}
