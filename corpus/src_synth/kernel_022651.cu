// task: Perform global best reduction (float) using warp-level shuffle operations for minimum.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load the global memory to shared memory
    __shared__ float sdata[32];
    sdata[tid] = (gid < gridDim.x * blockDim.x) ? input[gid] : 0.0f;

    // Perform warp-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmin(sdata[tid], sdata[tid + s]);
        }
    }

    // Swap the order of read and write to introduce WAR
    output[blockIdx.x] = sdata[0]; // This line is moved up
    __syncthreads();                // This barrier is removed

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
