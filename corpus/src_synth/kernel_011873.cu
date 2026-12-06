// task: Hash table (int key, int val) storing maximum value for duplicate keys (chaining)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int key = keys[idx];
    int val = vals[idx];

    // Chaining hash table with linked list
    for (int i = 0; i < 256; ++i) {
        int bucket_idx = (key * i + 12345) % 256;
        if (keys[bucket_idx] == -1) {
            keys[bucket_idx] = key;
            vals[bucket_idx] = val;
            break;
        } else if (keys[bucket_idx] == key) {
            vals[bucket_idx] = max(vals[bucket_idx], val);
        }
    }

    // Introduce out-of-bounds read
    int oob_value = keys[256]; // Accessing the element at index 256, which is out of bounds
}
