// task: Chained hash table lookup (struct_point3D key) with a custom struct hash
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   kTable - device pointer to hash table, kCount - number of entries in hash table, kKey - key to search for
// bounds: kTable must be allocated and accessible, kCount must be non-negative, kKey is a valid struct_point3D
// launch: grid stride loop, linear memory access

struct struct_point3D {
    float x;
    float y;
    float z;
};

__device__ unsigned int hash(const struct_point3D& key) {
    return static_cast<unsigned int>(key.x * 17 + key.y * 23 + key.z * 29);
}

extern "C" __global__ void kernel_entry(struct_point3D* kTable, unsigned int kCount, struct_point3D kKey) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kCount) return;

    unsigned int h = hash(kKey);
    unsigned int step = 1;
    unsigned int currentIdx = h % kCount;

    while (true) {
        struct_point3D entry = kTable[currentIdx];
        if (entry.x == kKey.x && entry.y == kKey.y && entry.z == kKey.z) {
            // Found the key, do something with it
            break;
        }
        currentIdx = (currentIdx + step) % kCount;
        step++;
        if (step > kCount) break; // Prevent infinite loop in case of bad hash function or collision handling
    }

    if (threadIdx.x == 0) {
        __syncthreads();
    }
}
