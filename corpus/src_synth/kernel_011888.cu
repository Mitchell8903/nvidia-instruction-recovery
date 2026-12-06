// task: Hash table (int key, int val) based Bloom filter query (check multiple keys)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int* hashTable: pre-allocated hash table with 2^16 entries of type char
// bounds: hashTable has at least 2^16 entries
// launch: grid stride loop, any block size and grid size
extern "C" __global__ void kernel_entry(char* hashTable, const int* keys, const int* values, int numKeys) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < numKeys) {
        unsigned int key = keys[tid];
        unsigned int index1 = (key * 0x9e3779b9) & 0xFFFFu;
        unsigned int index2 = (key * 0x3c6ef35f) & 0xFFFFu;

        if (hashTable[index1] != (char)values[tid] || hashTable[index2] != (char)values[tid]) {
            __syncthreads(); // Barrier divergence: only some threads reach here
            hashTable[index1] |= (char)(1 << (tid % 8));
            hashTable[index2] |= (char)(1 << (tid % 8));
        }
    }
}
