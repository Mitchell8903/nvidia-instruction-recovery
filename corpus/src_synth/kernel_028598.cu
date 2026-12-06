// task: Lookup float embedding using a hash table for sparse ID mapping
// injection_type: safe

#include <cuda_runtime.h>

// args:   ids (input IDs), embeddings (output embeddings), hashTable (hash table), tableSize (size of hash table)
// bounds: 0 <= ids[i] < tableSize for all i
// launch: grid stride loop, block size must be a power of two

__device__ float lookupEmbedding(int id, const float* embeddings, const int* hashTable, int tableSize) {
    int index = hashTable[id];
    if (index >= 0 && index < tableSize) {
        return embeddings[index];
    } else {
        return 0.0f; // default value for invalid ID
    }
}

extern "C" __global__ void kernel_entry(const int* ids, float* embeddings, const int* hashTable, int tableSize) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < gridDim.x * blockDim.x) {
        embeddings[tid] = lookupEmbedding(ids[tid], embeddings, hashTable, tableSize);
    }
}
