// task: Deduplicate int32 array by writing unique elements to a new array using a hash table.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: int32 array to deduplicate; output: deduplicated int32 array
// bounds: input size is non-negative, output size is at least input size
// launch: grid-stride loop over input

__device__ int hash(int key, int capacity) {
    return (key * 2654435769) % capacity;
}

extern "C" __global__ void kernel_entry(const int* input, int* output, int input_size, int output_size) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= input_size) return;

    __shared__ bool seen[256]; // Assuming capacity is at least 256
    bool local_seen = false;

    for (int i = 0; i < output_size; ++i) {
        int hash_value = hash(input[index], output_size);
        if (threadIdx.x == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        if (seen[hash_value]) {
            __syncthreads();
            return;
        }
        seen[hash_value] = true;
        __syncthreads();

        if (!local_seen && input[index] == output[i]) {
            local_seen = true;
        }
    }

    if (!local_seen) {
        output[atomicAdd((int*)output_size, 1)] = input[index];
    }
}
