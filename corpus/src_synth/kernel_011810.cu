// task: Chained hash table clear entire table of int-int pairs
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ptr_table: pointer to the hash table (int-int pairs), num_buckets: number of buckets in the hash table, num_pairs: total number of pairs in the hash table
// bounds: ptr_table is a valid pointer to an array of int-int pairs, num_buckets and num_pairs are non-negative integers
// launch: grid-stride loop with num_buckets blocks and 1 thread per block

extern "C" __global__ void kernel_entry(int* ptr_table, int num_buckets, int num_pairs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_buckets) {
        int* bucket_start = ptr_table + idx * 2; // Each bucket has two elements: key and value
        for (int i = 0; i < 2; ++i) {
            if (threadIdx.x % 2 == 0) { // Conditional barrier divergence
                __syncthreads();
            }
            bucket_start[i] = 0; // Clear each element in the bucket
        }
    }
}
