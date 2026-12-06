// task: Quadratic probing insert (int key, int val) using shared memory table
// injection_type: safe

#include <cuda_runtime.h>

#define TABLE_SIZE 1024

__device__ void quadratic_probing_insert(int* __restrict__ keys, int* __restrict__ vals, int key, int val) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= TABLE_SIZE) return;

    int idx = gid;
    for (int i = 0; i < TABLE_SIZE; ++i) {
        if (keys[idx] == -1) {
            keys[idx] = key;
            vals[idx] = val;
            return;
        }
        idx = (gid + i * i) % TABLE_SIZE;
    }

    // Handle collision if all slots are occupied
    keys[gid] = key;
    vals[gid] = val;
}

extern "C" __global__ void kernel_entry(int* __restrict__ keys, int* __restrict__ vals, int key, int val) {
    quadratic_probing_insert(keys, vals, key, val);
}
