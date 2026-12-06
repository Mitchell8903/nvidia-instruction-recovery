// task: Chained hash table concurrent lookup (int key) with shared memory bucket locks
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 1024
#define BUCKET_SIZE 8
#define LOCKED -1

extern "C" __global__ void kernel_entry(int* keys, int* values, int* locks, int key, int* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= TABLE_SIZE) return;

    __shared__ int shared_locks[BUCKET_SIZE];
    for (int i = 0; i < BUCKET_SIZE; ++i) {
        shared_locks[i] = locks[tid * BUCKET_SIZE + i];
    }
    __syncthreads();

    if (tid % 2 == 0) { // Removed the guard to serialize writes
        result[bid] = tid;
    }

    __syncthreads();
}
