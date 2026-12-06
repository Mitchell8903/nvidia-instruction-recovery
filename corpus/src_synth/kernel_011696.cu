// task: Linear probing lookup (int key) in a read-mostly table
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys: input int array, nkeys: number of keys, values: output int array, nvalues: size of value array
// bounds: 0 <= key < nkeys, 0 <= i < nvalues
// launch: grid-stride loop over keys

extern "C" __global__ void kernel_entry(const int* keys, int nkeys, int* values, int nvalues) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nkeys) return;

    long long hash = static_cast<long long>(keys[idx]) % nvalues;
    while (hash < 0) hash += nvalues; // Ensure non-negative index

    __shared__ int shared_values[256];
    if (threadIdx.x < nvalues) {
        shared_values[threadIdx.x] = values[threadIdx.x];
    }
    __syncthreads();

    int value;
    for (int i = 0; i < nvalues; ++i) {
        if (shared_values[hash % nvalues] == keys[idx]) {
            value = shared_values[hash];
            break;
        }
        hash++;
    }

    values[keys[idx]] = idx; // Injected WAW data race
}
