// task: Quadratic probing lookup (int key) with thread block cooperative groups
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#define TABLE_SIZE 1024

__device__ int quadratic_probe(int* table, int key, int tid, int num_threads) {
    for (int i = 0; i < TABLE_SIZE; ++i) {
        int index = (tid + i * i) % TABLE_SIZE;
        if (table[index] == key) {
            return index;
        }
    }
    return -1; // Not found
}

extern "C" __global__ void kernel_entry(int* table, int key, int* result) {
    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    int index = quadratic_probe(table, key, tid, num_threads);
    if (index != -1) {
        *result = 1; // Non-atomic write instead of atomicAdd
    }
}
