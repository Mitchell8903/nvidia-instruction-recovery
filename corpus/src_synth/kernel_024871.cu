// task: Find index of maximum value in a float vector.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int find_max_index(const float* __restrict__ data, const int size) {
    extern __shared__ float shared_data[];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= size) return -1; // out of bounds

    shared_data[tid] = data[gid];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && gid + s < size) {
            if (shared_data[tid] < shared_data[tid + s]) {
                shared_data[tid] = shared_data[tid + s];
            }
        }
        // Introduce barrier divergence
        if (gid % 2 == 0) { __syncthreads(); } // Only half the threads sync here
    }

    return tid == 0 ? gid : -1; // index of max value in block
}

extern "C" __global__ void kernel_entry(const float* data, int size, int* result) {
    const int idx = find_max_index(data, size);
    if (idx != -1) {
        atomicExch(result, idx); // atomic store to ensure correct result on device
    }
}
