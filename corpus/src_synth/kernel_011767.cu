// task: Double hashing lookup (int key) from a fixed-size table with overflow handling
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - int, hash1 and hash2 are pointers to unsigned long long tables of size 65536
// bounds: key must be in range [0, 4294967295]
// launch: grid stride loop with fixed-size table (2D block x=256, y=1)
extern "C" __global__ void kernel_entry(int *key, unsigned long long *hash1, unsigned long long *hash2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4294967295) return; // Bounds check

    unsigned long long k = key[idx];
    unsigned long long index1 = hash1[k % 65536];
    unsigned long long index2 = hash2[(k >> 16) % 65536];

    if (index1 == k || index2 == k) {
        // Key found
        key[idx] = -1; // Mark as found or handle as needed
    } else {
        // Handle overflow or collision as needed
        key[idx] = -2; // Placeholder for handling
    }
}
