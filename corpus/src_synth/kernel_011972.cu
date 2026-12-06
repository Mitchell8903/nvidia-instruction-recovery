// task: Intersection of two unsorted int arrays using a global hash table for B.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int* sizesA, int* sizesB, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int sizeA = sizesA[idx];
    int sizeB = sizesB[idx];

    __shared__ int hashTable[1024]; // Shared hash table for B
    if (threadIdx.x < 1024) {
        hashTable[threadIdx.x] = -1; // Initialize hash table with -1 (indicating empty)
    }
    __syncthreads();

    for (int i = 0; i < sizeA; ++i) {
        int valueA = A[idx * sizeA + i];
        bool found = false;
        for (int j = 0; j < 1024 && !found; ++j) {
            if (hashTable[j] == -1) break; // Stop at the first empty slot
            if (hashTable[j] == valueA) {
                found = true;
                break;
            }
        }
        if (!found) {
            int hashValue = abs(valueA) % 1024;
            while (hashTable[hashValue] != -1 && hashTable[hashValue] != valueA) {
                hashValue = (hashValue + 1) % 1024; // Linear probing
            }
            hashTable[hashValue] = valueA;
        }
    }

    __syncthreads();

    for (int i = 0; i < sizeB; ++i) {
        int valueB = B[idx * sizeB + i];
        if (threadIdx.x % 2 == 0) { // Divergent thread check
            int hashValue = abs(valueB) % 1024;
            while (hashTable[hashValue] != -1 && hashTable[hashValue] != valueB) {
                hashValue = (hashValue + 1) % 1024; // Linear probing
            }
            if (hashTable[hashValue] == valueB) {
                C[idx * sizeB + i] = valueB;
            } else {
                C[idx * sizeB + i] = -1; // Not found in A
            }
        }
    }
}
