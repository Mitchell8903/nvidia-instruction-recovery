// task: Linear probing insert (double key, double val) with FNV-1a hash
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* keys, double* vals, int capacity, double new_key, double new_val) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= capacity) return;

    unsigned long long hash = 0xcbf29ce484222325; // FNV-1a offset basis
    for (int i = 0; i < sizeof(double); ++i) {
        hash ^= ((unsigned char*)&new_key)[i];
        hash *= 1099511628211ULL;
    }

    long long pos = hash % capacity;
    while (true) {
        __syncthreads(); // Removed: Race condition here
        if (keys[pos] == 0.0) { // Assuming 0.0 is an unused marker
            keys[pos] = new_key;
            vals[pos] = new_val;
            break;
        }
        pos = (pos + 1) % capacity;
    }
}
