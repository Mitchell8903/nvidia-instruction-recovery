// task: Linear probing delete (int key) with tombstone marking
// injection_type: oob_write

#include <cuda_runtime.h>

#define TABLE_SIZE 1024
#define TOMBSTONE -1

__device__ bool probe(int* table, int key, int index, int& out_index) {
    for (int i = 0; i <= TABLE_SIZE; ++i) { // Change '<' to '<=' to introduce OOB write
        int idx = (index + i) % TABLE_SIZE;
        if (table[idx] == key) {
            out_index = idx;
            return true;
        } else if (table[idx] == TOMBSTONE) {
            out_index = idx;
            return false;
        }
    }
    out_index = -1; // Should never reach here with positive TABLE_SIZE
    return false;
}

extern "C" __global__ void kernel_entry(int* table, int key) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= TABLE_SIZE) {
        return;
    }
    
    int out_index;
    probe(table, key, index, out_index);
    if (out_index != -1) {
        table[out_index] = TOMBSTONE;
    }
}
