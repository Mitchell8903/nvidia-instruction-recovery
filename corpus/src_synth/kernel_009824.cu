// task: Generate a hash table of peptide sequences using `atomicCAS` for collision resolution (long long, `atomicCAS`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sequences: array of peptide sequence strings, hashTable: output hash table, size: number of sequences, bucketSize: size of each hash table bucket
// bounds: sequences and hashTable are valid pointers, size > 0, bucketSize > 0
// launch: one block per sequence, at least size threads

__device__ int calculateHash(long long hashKey, int bucketSize) {
    return hashKey % bucketSize;
}

extern "C" __global__ void kernel_entry(const char** sequences, int* hashTable, int size, int bucketSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        long long hashKey = 0;
        for (int i = 0; sequences[idx][i] != '\0'; ++i) {
            hashKey += static_cast<long long>(sequences[idx][i]);
        }

        int bucketIndex = calculateHash(hashKey, bucketSize);

        int attempt = 0;
        while (true) {
            if (hashTable[bucketIndex * bucketSize + attempt] == -1) {
                atomicCAS(&hashTable[bucketIndex * bucketSize + attempt], -1, idx);
                break;
            }
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent sync
            attempt = (attempt + 1) % bucketSize;
        }
    }
}
