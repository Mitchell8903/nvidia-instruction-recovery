// task: Hash table (int key, int val) for mapping global IDs to local IDs
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys: array of global IDs, vals: output array of local IDs, n: number of elements
// bounds: keys and vals must be at least n elements long
// launch: 1D grid with at least n threads

extern "C" __global__ void kernel_entry(int* keys, int* vals, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Simple hash function for demonstration purposes
        int local_id = keys[idx] % n;
        vals[idx] = local_id;  // Injected WAW data race here
    }
}
