// task: Quadratic probing delete (struct_vec3 key)
// injection_type: oob_write

#include <cuda_runtime.h>

typedef struct {
    float x, y, z;
} vec3;

__device__ bool equal(vec3 a, vec3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

extern "C" __global__ void kernel_entry(vec3* keys, vec3 key, int* occupied, char* tombstone, int capacity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;

    while (true) {
        if (!occupied[idx]) break; // Slot is empty
        if (equal(keys[idx], key)) { // Found the key
            tombstone[idx] = 1; // Mark as deleted
            break;
        }
        idx = (idx + 1) % capacity; // Quadratic probing
    }

    // Introduce out-of-bounds write by shifting the index by +1
    tombstone[idx + 1] = 2; // This write is out of bounds for some valid launch configurations
}
