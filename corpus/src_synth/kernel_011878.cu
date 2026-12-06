// task: Hash table (struct_custom key, struct_custom val) lookup with custom hash and equality functions
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys: array of keys to look up
// bounds: keys is a pointer to an array of length N
// launch: grid-stride loop, block size must be <= 256

struct struct_custom {
    int key;
    float val;
};

__device__ int custom_hash(int key) {
    return key % 1024; // Example hash function
}

__device__ bool custom_equal(struct_custom a, struct_custom b) {
    return a.key == b.key;
}

extern "C" __global__ void kernel_entry(struct_custom* keys, struct_custom* vals, int N, struct_custom target, struct_custom* results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    struct_custom key = keys[idx];
    int hash_idx = custom_hash(key.key);
    int stride = blockDim.x * gridDim.x;

    for (int i = 0; i < stride; ++i) {
        struct_custom entry = vals[hash_idx + i];
        if (custom_equal(entry, target)) {
            results[hash_idx] = entry; // Injected WAW data race
            return;
        }
    }

    results[idx].key = -1; // Not found
}
