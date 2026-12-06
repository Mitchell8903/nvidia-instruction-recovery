// task: Chained hash table insert (int key, int val) into array of fixed-size shared memory arrays
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key - integer key to insert; val - integer value to insert; size - size of the shared memory array; table - pointer to the shared memory array of pairs (key, val); occupied - pointer to the shared memory array indicating if a slot is occupied; idx - pointer to the current index
// bounds: 0 <= key < 2^31; 0 <= idx < size; size > 0; all elements in table and occupied are initialized before calling this kernel
// launch: grid-stride loop, linearly indexable shared memory arrays

__device__ int hash_function(int key, int size) {
    return abs(key % size);
}

extern "C" __global__ void kernel_entry(int key, int val, int size, int* table, bool* occupied, int* idx) {
    int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int local_idx = thread_idx / 2; // each pair occupies two slots
    int slot = hash_function(key, size);

    __shared__ int shared_table[512][2]; // fixed-size shared memory array for pairs (key, val)
    __shared__ bool shared_occupied[512]; // shared memory array indicating if a slot is occupied

    shared_table[thread_idx % 512][0] = table[local_idx * 2];
    shared_table[thread_idx % 512][1] = table[local_idx * 2 + 1];
    shared_occupied[thread_idx % 512] = occupied[local_idx];

    // Removed the synchronization barrier here
    while (!shared_occupied[slot]) {
        if (slot >= size) {
            return; // bounds check
        }

        if (thread_idx == slot * 2 && !shared_occupied[slot]) {
            shared_table[thread_idx][0] = key;
            shared_table[thread_idx][1] = val;
            shared_occupied[thread_idx] = true;

            table[local_idx * 2] = key; // This write will race with the read below
            table[local_idx * 2 + 1] = val;
            occupied[local_idx] = true;

            return;
        }

        __syncthreads();
    }
}
