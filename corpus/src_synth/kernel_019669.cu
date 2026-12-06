// task: Compute histogram of 3D point depths (float, shared memory).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   depth_ptr: pointer to input 3D points' depth values (float)
// bounds: depth_ptr points to an array of N float values where N is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be at least N

__device__ __forceinline__ int find_bucket(float depth, const float* buckets, int num_buckets) {
    for (int i = 0; i < num_buckets; ++i) {
        if (depth <= buckets[i]) return i;
    }
    return num_buckets - 1; // Overflow bucket
}

extern "C" __global__ void kernel_entry(float* depth_ptr, long long N, float* buckets, int num_buckets, int* histogram) {
    extern __shared__ float shared_bucket[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float depth = depth_ptr[idx];
    int bucket_id = find_bucket(depth, buckets, num_buckets);

    atomicAdd(&shared_bucket[bucket_id], 1);
    // Removed __syncthreads() to create WAR race

    if (threadIdx.x == 0) {
        for (int i = 0; i < num_buckets; ++i) {
            int global_idx = blockIdx.x * blockDim.x + i;
            if (global_idx < N) atomicAdd(&histogram[i], shared_bucket[i]);
        }
    }
}
