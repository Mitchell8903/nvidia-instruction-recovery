// task: Accumulate radiance into a pixel buffer with variance tracking (float4, shared memory, atomic)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pixelBuffer - float4 array to accumulate radiance into, pixelCount - number of pixels, sharedMemSize - size of shared memory
// bounds: pixelCount <= gridDim.x * blockDim.x
// launch: 1D block and grid

extern "C" __global__ void kernel_entry(float4* pixelBuffer, int pixelCount, float2* varianceBuffer) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + tid;

    if (pid >= pixelCount) return;

    extern __shared__ float4 sharedRadiance[];
    sharedRadiance[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();

    // Accumulate radiance into shared memory
    if (tid < pixelCount) {
        atomicAdd(&sharedRadiance[tid].x, pixelBuffer[pid].x);
        atomicAdd(&sharedRadiance[tid].y, pixelBuffer[pid].y);
        atomicAdd(&sharedRadiance[tid].z, pixelBuffer[pid].z);
        atomicAdd(&sharedRadiance[tid].w, pixelBuffer[pid].w);
    }

    // Reduce shared memory to single thread
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            atomicAdd(&sharedRadiance[tid].x, sharedRadiance[tid + s].x);
            atomicAdd(&sharedRadiance[tid].y, sharedRadiance[tid + s].y);
            atomicAdd(&sharedRadiance[tid].z, sharedRadiance[tid + s].z);
            atomicAdd(&sharedRadiance[tid].w, sharedRadiance[tid + s].w);
        }
    }
    __syncthreads();

    // Write result to global memory if thread 0
    if (tid == 0) {
        float4 sum = sharedRadiance[0];
        varianceBuffer[blockIdx.x] = make_float2(sum.w, 0.0f);
        atomicAdd(&pixelBuffer[pid].x, sum.x); // Removed __syncthreads() here
        atomicAdd(&pixelBuffer[pid].y, sum.y);
        atomicAdd(&pixelBuffer[pid].z, sum.z);
    }
}
