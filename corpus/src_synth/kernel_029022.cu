// task: Radix sort array of (key, value) pairs (int key, float value, LSB first)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define RADIX_BITS 4
#define BUCKETS 16

__device__ __forceinline__ int getKey(int *keys, long long idx) {
    return (keys[idx] >> (idx % RADIX_BITS)) & (BUCKETS - 1);
}

extern "C" __global__ void kernel_entry(int *d_keys, float *d_values, long long n) {
    extern __shared__ int shared_keys[];
    extern __shared__ float shared_values[];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long stride = blockDim.x * gridDim.x;

    for (long long i = tid; i < n; i += stride) {
        shared_keys[threadIdx.x] = d_keys[i];
        shared_values[threadIdx.x] = d_values[i];
        __syncthreads();
    }

    int count[BUCKETS] = {0};
    int offset[BUCKETS] = {0};

    for (int i = 0; i < RADIX_BITS * sizeof(int); i += RADIX_BITS) {
        for (long long j = tid; j < n; j += stride) {
            int key = getKey(shared_keys, j);
            count[key]++;
        }
        __syncthreads();

        if (tid == 0) {
            offset[1] = count[0];
            for (int k = 1; k < BUCKETS; ++k) {
                offset[k + 1] = offset[k] + count[k];
            }
        }

        for (long long j = tid; j < n; j += stride) { // Removed __syncthreads() here
            int key = getKey(shared_keys, j);
            int dest_idx = offset[key]++;
            d_keys[dest_idx] = shared_keys[j];
            d_values[dest_idx] = shared_values[j];
        }
    }

    for (long long i = tid; i < n; i += stride) {
        shared_keys[threadIdx.x] = d_keys[i];
        shared_values[threadIdx.x] = d_values[i];
        __syncthreads();
    }

    for (int pass = 1; pass < sizeof(int); ++pass) {
        for (long long j = tid; j < n; j += stride) {
            int key = (shared_keys[j] >> pass) & (BUCKETS - 1);
            int dest_idx = offset[key]++;
            d_keys[dest_idx] = shared_keys[j];
            d_values[dest_idx] = shared_values[j];
        }
    }

    for (long long i = tid; i < n; i += stride) {
        d_keys[i] = shared_keys[i];
        d_values[i] = shared_values[i];
    }
}
