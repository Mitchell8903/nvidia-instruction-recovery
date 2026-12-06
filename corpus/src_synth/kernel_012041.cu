// task: Deduplicate an unsorted float array using a global hash set, writing to a new array.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array of floats, size: number of elements in input, output: output array for unique elements
// bounds: 0 <= size <= 1048576
// launch: grid-stride loop with block size up to 256

__device__ bool insert_if_not_exists(float* set, int& count, float value) {
    int idx = atomicAdd(&count, 1);
    if (idx < count) {
        set[idx] = value;
        return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, char* set, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    __shared__ float shared_set[256];
    int shared_count = 0;

    // Load elements into shared memory
    shared_set[threadIdx.x] = input[tid];
    __syncthreads();

    // Insert unique elements into global set
    for (int i = threadIdx.x; i < shared_count; i += blockDim.x) {
        if (!insert_if_not_exists(output, shared_count, shared_set[i])) {
            atomicAdd(&shared_count, 1);
        }
    }

    __syncthreads();

    // Write unique elements back to output
    if (tid < shared_count) {
        output[threadIdx.x + blockIdx.x * blockDim.x] = shared_set[threadIdx.x];
    }
}
