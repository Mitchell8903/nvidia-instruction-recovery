// task: Deduplicate an array of hash values, keeping unique hashes.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of hash values, output: output array for unique hashes, size: number of elements in input
// bounds: input and output arrays must be at least 'size' elements long
// launch: 1D launch with grid-stride loop

extern "C" __global__ void kernel_entry(char* input, char* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    char value = input[idx];
    bool is_unique = true;

    for (long long i = 0; i < idx; ++i) {
        if (input[i] == value) {
            is_unique = false;
            break;
        }
    }

    if (is_unique) {
        output[atomicAdd(reinterpret_cast<int*>(output + size), 1)] = value; // Removed __syncthreads()
    }
}
