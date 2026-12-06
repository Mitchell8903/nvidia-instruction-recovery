// task: Copy float embedding vector from shared to global memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src (input float array), dest (output float array)
// bounds: 0 <= i < N, where N is the length of the input and output arrays
// launch: N elements per block, ceil(N / blockDim.x) blocks

__device__ __inline__ void copySharedToGlobal(float* sharedMem, float* globalMem, int idx) {
    if (idx >= 0 && idx < blockDim.x) {
        globalMem[idx] = sharedMem[idx]; // Removed conditional guard
    }
}

extern "C" __global__ void kernel_entry(const float* src, float* dest, const int N) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < N) {
        s_data[tid] = src[gid];
    }
    __syncthreads();

    copySharedToGlobal(s_data, dest, 0); // All threads write to the same address
}
