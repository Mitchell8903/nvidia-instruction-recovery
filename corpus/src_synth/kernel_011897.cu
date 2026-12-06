// task: Hash table (int key, float val) with atomicMax to store maximum value for key
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys: input keys, values: input values, size: number of elements
// bounds: size must be non-negative and less than or equal to shared memory size
// launch: grid-stride loop with block size <= 1024

__device__ float atomicMaxFloat(float* address, float value) {
    int int_address = reinterpret_cast<int>(address);
    unsigned int old = __int_as_float(atomicCAS((unsigned int*)int_address, __float_as_int(*address), __float_as_int(value)));
    return __int_as_float(old);
}

extern "C" __global__ void kernel_entry(int* keys, float* values, float* hash_table, int size) {
    int tid = threadIdx.x;
    int key_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (key_index >= size) return;

    int key = keys[key_index];
    float value = values[key_index];

    // Simple hash function to map key to shared memory index
    int table_index = abs(key) % 1024; // Assuming shared memory can hold at least 1024 elements

    __shared__ float shared_table[1024];

    if (tid < 1024) {
        shared_table[tid] = -1.0f; // Initialize with a value smaller than any possible input
    }
    __syncthreads();

    atomicMaxFloat(&shared_table[table_index], value);

    if (tid % 2 == 0) { // Divergent barrier
        __syncthreads();
    }

    hash_table[key_index] = shared_table[table_index];
}
