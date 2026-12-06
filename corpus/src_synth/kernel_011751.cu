// task: Double hashing concurrent lookup (int key) with shared memory for current probes
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys - input array of integer keys to look up
// bounds: 0 <= index < gridDim.x * blockDim.x
// launch: Grid-stride loop with shared memory for current probes

extern "C" __global__ void kernel_entry(int* keys, int* results) {
    extern __shared__ int probes[];

    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Double hashing parameters
    const int hash1 = idx % 1031;
    const int hash2 = 137 - (idx % 137);

    int probe = hash1;
    int offset = 0;
    while (true) {
        if (probes[offset] == -1) {
            // Not found
            results[idx] = -1;
            break;
        } else if (probes[offset] == keys[idx]) {
            // Found
            results[idx] = idx + offset * gridDim.x * blockDim.x;
            break;
        }
        probe += hash2;
        offset++;
    }
}
