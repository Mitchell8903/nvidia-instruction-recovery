// task: General: Copy float data from global to shared memory for block processing
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: Pointer to source data in global memory; dst: Pointer to destination data in shared memory
// bounds: src must be allocated with at least blockDim.x elements, dst must have at least blockDim.x bytes of shared memory
// launch: grid size and block size must match

__device__ void load_shared(float* __restrict__ src, float* __restrict__ dst, int tid) {
    if (tid < blockDim.x) {
        dst[tid] = src[tid];
    }
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int n) {
    int tid = threadIdx.x;
    load_shared(src, dst, tid); // Removed __syncthreads() to introduce WAR race
}
