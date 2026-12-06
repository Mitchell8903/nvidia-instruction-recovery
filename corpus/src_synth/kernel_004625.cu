// task: Sort `int` array based on even/odd parity of elements (partitioning)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A[] - input/output array to be sorted
// bounds: A[] must have at least one element
// launch: None, kernel is launched externally with appropriate grid/block size

__device__ int exchange(int* a, int* b) {
    int temp = *a;
    *a = *b;
    *b = temp;
    return 0;
}

extern "C" __global__ void kernel_entry(int* A, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    while (true) {
        bool swapped = false;
        for (int i = tid; i < n - 1; i += blockDim.x * gridDim.x) {
            if ((A[i] & 1) != (A[i + 1] & 1)) {
                swapped = true;
                exchange(&A[i], &A[i + 1]);
            }
        }
        __syncthreads();
        if (!swapped) break;
    }
}
