// task: Symmetric difference of two unsorted int arrays (A Δ B) using global hash tables.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array 1
//         B - input array 2
//         sizeA - size of array A
//         sizeB - size of array B
// bounds: None (assumed to be non-empty)
// launch: grid-stride loop with dynamic shared memory for hashing

extern "C" __global__ void kernel_entry(int* A, int* B, int sizeA, int sizeB) {
    const int hashSize = 1 << 10; // 1024
    extern __shared__ int hashTable[];

    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    if (tid < hashSize) {
        hashTable[tid] = 0;
    }
    __syncthreads();

    for (int i = tid; i < sizeA; i += stride) {
        const int key = A[i];
        hashTable[key % hashSize] |= 1; // OUT-OF-BOUNDS WRITE: hashTable[key % hashSize + 1]
    }

    __syncthreads();

    for (int i = tid; i < sizeB; i += stride) {
        const int key = B[i];
        hashTable[key % hashSize] ^= 1;
    }

    __syncthreads();

    if (tid < sizeA + sizeB) {
        const int key = (tid < sizeA ? A[tid] : B[tid - sizeA]);
        if ((hashTable[key % hashSize] & 1) == 1) {
            // Output the symmetric difference element
            // This part is assumed to be handled by the host code after kernel execution
        }
    }
}
