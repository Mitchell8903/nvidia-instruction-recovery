// task: Intersection of two sorted unsigned int arrays, storing common elements.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a1: Pointer to the first sorted array
//         n1: Number of elements in the first array
//         a2: Pointer to the second sorted array
//         n2: Number of elements in the second array
//         result: Pointer to the output buffer for common elements
// bounds: Both arrays are sorted and contain only unsigned integers.
// launch: Grid size (1), Block size (1) or any multiple thereof.
extern "C" __global__ void kernel_entry(const unsigned int* a1, const unsigned int* a2, unsigned int* result, int n1, int n2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1) return;

    int i = 0, j = 0;
    while (i < n1 && j < n2) {
        if (a1[i] == a2[j]) {
            result[idx] = a1[i];
            idx++;
            if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
            if (idx >= n1) return;
        }
        if (a1[i] <= a2[j]) i++;
        else j++;
    }
}
