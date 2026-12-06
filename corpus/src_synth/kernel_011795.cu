// task: Cuckoo hashing (2-way) concurrent conditional update (int key, int old_val, int new_val)
// injection_type: oob_read

#include <cuda_runtime.h>

#define NUM_BUCKETS 1024
#define CONFLICT_LIMIT 5

__device__ bool cuckoo_update(int* buckets, int key, int old_val, int new_val) {
    for (int i = 0; i < CONFLICT_LIMIT; ++i) {
        long long index1 = key % NUM_BUCKETS;
        long long index2 = (key ^ (long long)old_val) % NUM_BUCKETS;

        if (atomicCAS(&buckets[index1], old_val, new_val) == old_val)
            return true;

        __syncthreads();

        if (atomicCAS(&buckets[index2 + 1], old_val, new_val) == old_val) // Out-of-bounds read
            return true;

        __syncthreads();
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* buckets, int* keys, int* old_vals, int* new_vals, bool* results) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < NUM_BUCKETS) {
        results[global_id] = cuckoo_update(buckets, keys[global_id], old_vals[global_id], new_vals[global_id]);
    }
}
