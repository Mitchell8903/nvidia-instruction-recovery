// task: Quadratic probing lookup (float key) using custom float hash
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys:   Input array of keys (float)
//         values: Input array of values corresponding to keys (float)
//         hash:   Custom hash function for keys (int (*)(float))
//         size:   Size of the input arrays (int)
// bounds: size > 0, keys and values are not null
// launch: grid stride loop
extern "C" __global__ void kernel_entry(float* keys, float* values, int (*hash)(float), int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float key = keys[idx];
    int hash_val = hash(key);
    int probe_step = 1;
    int offset = hash_val % size;
    int current_idx = offset;

    while (true) {
        __syncthreads();

        // Check bounds and value presence
        if (current_idx < size && values[current_idx] != 0.0f) {
            float stored_key = keys[current_idx];
            if (stored_key == key) {
                // Found the key, update value
                values[current_idx] = key * key;
                break;
            }
        }

        // Quadratic probing
        offset += probe_step * probe_step;
        probe_step++;
        current_idx = offset % size + 1; // oob_read vulnerability
    }
}
