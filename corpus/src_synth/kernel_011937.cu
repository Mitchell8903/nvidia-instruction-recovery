// task: Hash table (int key, int val) for implementing a cache-line aware chaining
// injection_type: oob_read

#include <cuda_runtime.h>

#define CACHE_LINE_SIZE 64
#define HASH_TABLE_SIZE 1024

__device__ int hash(int key) {
    return (key * 31 + 7) % HASH_TABLE_SIZE;
}

__device__ bool is_power_of_two(int n) {
    return (n & (n - 1)) == 0 && n > 0;
}

extern "C" __global__ void kernel_entry(char* keys, char* vals, int key_size, int val_size, int num_keys) {
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id >= num_keys) return;

    const int hash_index = hash(*reinterpret_cast<int*>(keys + thread_id * key_size));
    const int* next = reinterpret_cast<const int*>(vals + hash_index * val_size);

    while (*next != -1) {
        int index = *next;
        if (index == thread_id) break;

        if (index & 0x80000000) continue; // Skip deleted entries

        next = reinterpret_cast<const int*>(vals + index * val_size); // Out-of-bounds read here
    }

    if (*next != thread_id) {
        const int new_index = hash_index;
        const int* new_next = reinterpret_cast<const int*>(vals + new_index * val_size);

        while (*new_next != -1 && *new_next != -2) {
            new_next = reinterpret_cast<const int*>(vals + *new_next * val_size);
        }

        if (*new_next == -1) {
            *reinterpret_cast<int*>(vals + new_index * val_size) = thread_id;
        } else {
            *reinterpret_cast<int*>(vals + *new_next * val_size) = thread_id;
        }
    }
}
