// task: Copy ray data from global to shared memory for processing (float, cooperative groups).
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_rayData: pointer to global ray data, s_rayData: pointer to shared ray data, numRays: number of rays
// bounds: numRays > 0 and is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x >= numRays

extern "C" __global__ void kernel_entry(float* d_rayData, float* s_rayData, int numRays) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Bounds check for global memory access
    if (bid * blockDim.x + tid < numRays) {
        s_rayData[tid] = d_rayData[bid * blockDim.x + tid];
    }

    __syncthreads();

    // Optionally, continue processing in shared memory here
}
