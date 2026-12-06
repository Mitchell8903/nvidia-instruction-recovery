// task: Hash table (int key, int val) using fine-grained locking per bucket with __threadfence_system
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define BUCKETS 128
#define LOCKED -1

__device__ int hash(int key) {
    return abs(key % BUCKETS);
}

__device__ bool try_lock(int* lock, int expected) {
    return atomicCAS(lock, expected, 0) == expected;
}

__device__ void unlock(int* lock) {
    __threadfence_system();
    *lock = LOCKED;
}

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* locks, int* new_keys, int* new_vals, int num_keys) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= num_keys) return;

    int key = new_keys[tid];
    int val = new_vals[tid];

    int bucket = hash(key);
    int lock_index = bucket % BUCKETS;

    while (!try_lock(&locks[lock_index], LOCKED)) {
        // Busy-wait with a minimal delay
        __syncthreads();
    }

    if (threadIdx.x < 16) {  // Divergent barrier
        __syncthreads();
    }

    if (keys[bucket] == key) {
        vals[bucket] = val;
    } else {
        keys[bucket] = key;
        vals[bucket] = val;
    }

    unlock(&locks[lock_index]);
}
