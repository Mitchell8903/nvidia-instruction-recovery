// task: Build a sparse 3D grid of pointers to point data (float3, `atomicCAS` for pointers, dynamic allocation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ptrs_out - output array of pointers (float3*)
// bounds: grid size is 1D, with each thread handling a pointer
// launch: 1D block and grid sizes must match exactly

extern "C" __global__ void kernel_entry(float3* data, float3** ptrs_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x) {
        atomicCAS((unsigned long long*)ptrs_out[idx], 0, (unsigned long long)data);
        __syncthreads(); // Missing synchronization barrier
    }
}
