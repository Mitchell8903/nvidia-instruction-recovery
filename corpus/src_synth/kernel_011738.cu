// task: Quadratic probing lookup (int key) with pre-computed probe sequence
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* values, int* probed_indices, int num_probes, int table_size, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_probes) return;

    int key = keys[idx];
    for (int i = 0; i < num_probes; ++i) {
        int probe_index = probed_indices[idx * num_probes + i] % table_size;
        if (probe_index < 0 || probe_index >= table_size) continue; // Bounds check
        if (keys[probe_index] == key) {
            result[idx] = values[probe_index]; // WAW race here
            return;
        }
    }
    result[idx] = -1; // Key not found
}
