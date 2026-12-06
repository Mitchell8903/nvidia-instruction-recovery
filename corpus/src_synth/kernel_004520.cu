// task: Heapify a global array of integers (build max-heap)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - pointer to the array to heapify; n - number of elements in the array
// bounds: A must be non-empty, n must be >= 1 and <= the actual size of A
// launch: Grid-stride loop, full blocks, no shared memory

extern "C" __global__ void kernel_entry(int* A, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int rootIdx = 0;
        while (idx > rootIdx) {
            int parentIdx = (idx - 1) / 2;
            if (A[idx] <= A[parentIdx]) break;
            int temp = A[idx];
            A[idx] = A[parentIdx];
            A[parentIdx] = temp;
            idx = parentIdx;
        }
    }
    __syncthreads(); // Introduce barrier divergence
}
