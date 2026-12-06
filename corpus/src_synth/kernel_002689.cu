// task: Merge multiple accumulation buffers for final image (float4 bufferA, float4 bufferB, float4 output, atomic add).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ __forceinline__
void safeAtomicAdd(float4* output, const float4& value) {
    atomicAdd(&output->x, value.x);
    atomicAdd(&output->y, value.y);
    atomicAdd(&output->z, value.z);
    atomicAdd(&output->w, value.w);
}

extern "C" __global__ void kernel_entry(float4* bufferA, float4* bufferB, float4* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= output->x) return;

    safeAtomicAdd(&output[x], bufferA[x]);
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    safeAtomicAdd(&output[x], bufferB[x]);
}
