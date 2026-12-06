// task: Chained hash table insert (long long key, long long val) using MurmurHash3 and global lists
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   key - 8-byte hash key, val - 8-byte value to insert, bucket_count - size of buckets list, buckets - pointer to buckets list
// bounds: bucket_count is a power of two and at least 16
// launch: grid stride loop with block size of 256

__device__ inline unsigned long long murmurhash3(const char* key, int len) {
    unsigned long long h = 0;
    // Simple MurmurHash3 implementation for 8-byte keys
    h ^= ((unsigned long long)(key[7]) << 56);
    h ^= ((unsigned long long)(key[6]) << 48);
    h ^= ((unsigned long long)(key[5]) << 40);
    h ^= ((unsigned long long)(key[4]) << 32);
    h ^= ((unsigned long long)(key[3]) << 24);
    h ^= ((unsigned long long)(key[2]) << 16);
    h ^= ((unsigned long long)(key[1]) << 8);
    h ^= (unsigned long long)key[0];
    h *= 0xc6a4aa975bd46f13;
    h += 0xe6546b64c20c2261;
    h ^= h >> 47;
    return h;
}

extern "C" __global__ void kernel_entry(const char* keys, long long* vals, int bucket_count, unsigned long long* buckets) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bucket_count) return;

    unsigned long long hash_key = murmurhash3(keys + idx * 8, 8);
    unsigned long long bucket_index = hash_key & (bucket_count - 1);

    __shared__ unsigned long long shared_buckets[256];

    // Load shared memory
    if (threadIdx.x < 256) {
        shared_buckets[threadIdx.x] = buckets[bucket_index + threadIdx.x];
    }
    __syncthreads();

    // Chained hash table insert
    bool inserted = false;
    unsigned long long current_bucket = bucket_index;
    while (!inserted && current_bucket < bucket_count) {
        if (shared_buckets[current_bucket & 255] == 0 || shared_buckets[current_bucket & 255] == hash_key) {
            buckets[bucket_index + current_bucket % 256] = hash_key;
            vals[bucket_index + current_bucket % 256] = vals[idx];
            inserted = true;
        }
        __syncthreads();
        if (!inserted) {
            current_bucket += 1;
            if (threadIdx.x == 0) { // divergent_thread vulnerability
                shared_buckets[(current_bucket & 255)] = buckets[current_bucket & (bucket_count - 1)];
            }
        }
    }
}
