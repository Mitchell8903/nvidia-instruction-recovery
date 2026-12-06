// task: Chained hash table lookup (int key) with warp-level list traversal for small buckets
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key: int, hash_table: int*, bucket_size: int, num_buckets: int
// bounds: hash_table points to a valid array of size at least (num_buckets * bucket_size)
// launch: gridDim.x * blockDim.x >= num_buckets

__device__ __forceinline__ int warp_reduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(int key, int* hash_table, int bucket_size, int num_buckets) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_buckets) return;

    int index = key % num_buckets;
    int base_index = index * bucket_size;
    int found = 0;

    for (int i = 0; i < bucket_size; ++i) {
        if (hash_table[base_index + i] == key) {
            found = 1;
            break;
        }
    }

    __shared__ int shared_found[32];
    shared_found[threadIdx.x] = found;

    __syncthreads(); // Missing sync barrier here

    found = warp_reduce(shared_found[threadIdx.x]);
    if (threadIdx.x == 0 && found) {
        atomicAdd(hash_table + base_index, 1);
    }
}
