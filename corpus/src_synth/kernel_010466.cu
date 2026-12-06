// task: Grid-level sum reduction using atomics and global memory synchronization (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input array of float elements
// bounds: input size is a power of 2
// launch: grid size = block size; each thread sums elements in its global memory section

__device__ float atomic_add(float* address, float value) {
    return atomicAdd(address, value);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    __shared__ float shared_data[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    shared_data[tid] = (gid < size) ? input[gid] : 0.0f;
    __syncthreads();

    // Perform grid-stride reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomic_add(&output[blockIdx.x], shared_data[0]);
    }
}
