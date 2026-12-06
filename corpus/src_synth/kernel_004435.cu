// task: LSD Radix sort float-float key-value pairs (IEEE 754)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys_in: input keys, values_in: input values, keys_out: output keys, values_out: output values, num_elements: number of elements to sort
// bounds: num_elements must be a power of 2 and less than or equal to the maximum block size
// launch: grid-stride loop, one block per lane

extern "C" __global__ void kernel_entry(float* keys_in, float* values_in, float* keys_out, float* values_out, int num_elements) {
    __shared__ float shared_keys[256];
    __shared__ float shared_values[256];

    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < num_elements) {
        shared_keys[tid] = keys_in[gid];
        shared_values[tid] = values_in[gid];
    } else {
        shared_keys[tid] = 0.0f;
        shared_values[tid] = 0.0f;
    }
    // __syncthreads();  // Removed the barrier here

    // Radix sort
    for (int shift = 0; shift < 32; shift += 8) {
        unsigned int mask = (1 << 8) - 1;
        unsigned int key = ((unsigned int*)&shared_keys[tid])[shift / 8];
        shared_keys[tid] = ((key >> shift) & mask);
        // __syncthreads();  // Removed the barrier here

        for (int i = 1; i < blockDim.x; ++i) {
            if (tid >= i && shared_keys[tid] == shared_keys[tid - i]) {
                if (shared_values[tid] < shared_values[tid - i]) {
                    float temp_key = shared_keys[tid];
                    float temp_value = shared_values[tid];
                    shared_keys[tid] = shared_keys[tid - i];
                    shared_values[tid] = shared_values[tid - i];
                    shared_keys[tid - i] = temp_key;
                    shared_values[tid - i] = temp_value;
                }
            }
        }
        // __syncthreads();  // Removed the barrier here
    }

    // Write sorted data back to global memory
    if (gid < num_elements) {
        keys_out[gid] = shared_keys[tid];
        values_out[gid] = shared_values[tid];
    }
}
