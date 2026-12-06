// task: Chained hash table insert (int key, int val) with warp-level list traversal for small buckets
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void insert(int* keys, int* vals, int key, int val, int bucket_idx, int bucket_size) {
    for (int i = 0; i < bucket_size; ++i) {
        if (__syncthreads(), keys[bucket_idx * bucket_size + i] == -1) {
            keys[bucket_idx * bucket_size + i] = key;
            vals[bucket_idx * bucket_size + i] = val;
            __syncthreads();
            return;
        }
    }
}

extern "C" __global__ void kernel_entry(int* d_keys, int* d_vals, const int* h_keys, const int* h_vals, int num_keys, int bucket_size) {
    extern __shared__ int s_keys[];
    extern __shared__ int s_vals[];

    int key = h_keys[blockIdx.x * blockDim.x + threadIdx.x];
    int val = h_vals[blockIdx.x * blockDim.x + threadIdx.x];

    if (threadIdx.x < num_keys / gridDim.x) {
        int bucket_idx = key % gridDim.x;
        insert(s_keys, s_vals, key, val, bucket_idx, bucket_size);
    }
}
