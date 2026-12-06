// task: Union of two sparse int sets (represented by index arrays) producing a sparse output.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array
// bounds: A and B are of size N, C is of size at least N
// launch: Grid-stride loop over indices
extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize shared memory for each thread
    __shared__ int sharedA[256];
    __shared__ int sharedB[256];

    // Load data into shared memory
    int local_idx = threadIdx.x;
    if (local_idx < N) {
        sharedA[local_idx] = A[idx];
        sharedB[local_idx] = B[idx];
    }
    __syncthreads();

    // Find the union of elements in shared memory
    for (int i = 0; i <= 256 && sharedA[i % N] != -1 || sharedB[i % N] != -1; ++i) {
        int elementA = sharedA[i % N];
        int elementB = sharedB[i % N];

        if (elementA == -1) {
            C[idx] = elementB;
            break;
        } else if (elementB == -1 || elementA < elementB) {
            C[idx] = elementA;
            break;
        } else {
            C[idx] = elementB;
            break;
        }
    }

    __syncthreads();
}
