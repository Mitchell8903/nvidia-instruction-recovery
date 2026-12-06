// task: Double hashing delete (float key) marking tombstone with global memory flag
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define BUCKET_SIZE 1024
#define MAX_ITERATIONS 10

extern "C" __global__ void kernel_entry(float* keys, float* tombstones, int key_count) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= key_count) return;

    const float target_key = keys[index];
    bool found = false;

    for (int i = 0; i < MAX_ITERATIONS && !found; ++i) {
        long long hash1 = int(target_key * 3.141592653589793f) % BUCKET_SIZE;
        long long hash2 = int(target_key * 2.718281828459045f) % BUCKET_SIZE;

        if (hash1 < 0) hash1 += BUCKET_SIZE;
        if (hash2 < 0) hash2 += BUCKET_SIZE;

        long long pos = hash1;
        for (int j = 0; j < BUCKET_SIZE && !found; ++j) {
            if (keys[pos] == target_key) {
                tombstones[pos] = -1.0f;
                found = true;
            } else if (tombstones[pos] != 0.0f) {
                pos = (pos + hash2) % BUCKET_SIZE;
            }
        }

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
    }
}
