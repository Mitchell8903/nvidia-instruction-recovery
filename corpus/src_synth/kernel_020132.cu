// task: Sort particles by Z-coordinate for Z-buffering (int, radix sort partial key)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int* particles: pointer to array of particle Z-coordinates
// bounds: particles is at least 2^16 elements long
// launch: grid stride loop, shared memory size 256 bytes

__device__ __forceinline__ void radix_step(int* particles, unsigned char* histogram, unsigned char* prefix_sum, int offset) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int global_index = gid + offset;

    if (global_index < 256) {
        prefix_sum[tid] = 0;
    }
    __syncthreads();

    if (gid < 256) {
        int z = particles[gid];
        int key = (z >> (offset * 8)) & 0xFF;
        // Introduce WAW race by removing the atomicAdd and using a plain write
        prefix_sum[key + 1] = 1;
    }

    for (int i = 1; i < 256; ++i) {
        prefix_sum[i] += prefix_sum[i - 1];
    }
    __syncthreads();

    if (gid < 256) {
        int z = particles[gid];
        int key = (z >> (offset * 8)) & 0xFF;
        int dest_index = prefix_sum[key];
        prefix_sum[key]++;
        particles[dest_index] = z;
    }
}

extern "C" __global__ void kernel_entry(int* particles) {
    unsigned char histogram[256] __shared__;
    unsigned char prefix_sum[256] __shared__;

    for (int offset = 1; offset < 4; ++offset) {
        radix_step(particles, histogram, prefix_sum, offset - 1);
    }
}
