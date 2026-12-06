// task: Concurrent hash table (float key, float val) build from unsorted input array using chaining
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys_in - input array of keys, values_in - input array of values
// bounds: keys_in and values_in must be at least size * 4 bytes long to accommodate float arrays
// launch: gridDim.x * blockDim.x should be equal to the number of unique keys

extern "C" __global__ void kernel_entry(float* keys_out, float* values_out, const float* keys_in, const float* values_in, int size) {
    extern __shared__ float shared_memory[];
    float* shared_keys = shared_memory;
    float* shared_values = shared_memory + size;

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < size) {
        shared_keys[tid] = keys_in[gid];
        shared_values[tid] = values_in[gid];
    }

    // Removed __syncthreads() here to introduce a race

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && gid + tid < size) {
            int other_gid = gid + stride;
            if (shared_keys[tid] == shared_keys[other_gid]) {
                shared_values[tid] += shared_values[other_gid];
            }
        }
        __syncthreads();
    }

    if (gid < size && tid == 0) {
        keys_out[gid / blockDim.x] = shared_keys[tid];
        values_out[gid / blockDim.x] = shared_values[tid];
    }
}
