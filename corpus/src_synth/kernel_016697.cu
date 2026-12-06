// task: Insert `struct Transaction {int id; double value; long time;}` into a `global hash table` for concurrent lookups.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 1024

typedef struct {
    int id;
    double value;
    long time;
} Transaction;

__device__ __inline__ int hash(int key) {
    return key % TABLE_SIZE;
}

extern "C" __global__ void kernel_entry(Transaction* transactions, int count, Transaction* table) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    int key = transactions[tid].id;
    int idx = hash(key);

    while (__ldg(&table[idx].id) != -1 && __ldg(&table[idx].id) != key) {
        idx = (idx + 1) % TABLE_SIZE;
    }

    table[idx] = transactions[tid]; // Removed __syncthreads()
}
