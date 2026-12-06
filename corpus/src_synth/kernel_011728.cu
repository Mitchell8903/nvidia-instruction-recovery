// task: Quadratic probing insert (int key, int val) into prime-sized table
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   key (int): the key to insert, val (int): the value to associate with the key, table (int*): the hash table, size (int): the size of the hash table
// bounds: size is a prime number and greater than 0
// launch: grid stride loop over keys; assumes no collisions

__device__ int hash(int key, int size) {
    return key % size;
}

extern "C" __global__ void kernel_entry(int key, int val, int* table, int size) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < size) {
        int h = hash(key, size);
        int i = 0;
        do {
            int j = (h + i * i) % size;
            if (table[j] == -1) { // empty slot found
                table[j] = key;
                __syncthreads(); // Divergent thread vulnerability
                table[j + size / 2] = val;
                break;
            }
            ++i;
        } while (i < size);
    }
}
