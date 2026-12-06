// task: Reduce gBest position (float) using a warp-level reduction and then an atomic global update.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *gBest, float *local_gBests, int numElements) {
    extern __shared__ float s_data[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load local gBest values into shared memory
    if (i < numElements) {
        s_data[tid] = local_gBests[i];
    } else {
        s_data[tid] = __int_as_float(0x7FFFFFFF); // Positive infinity
    }
    __syncthreads();

    // Warp-level reduction
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            s_data[tid] = fminf(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }

    // Reduce remaining elements in warp
    for (unsigned int s = 32; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            s_data[tid] = fminf(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }

    // Swap read and write phases
    float result = s_data[0];
    atomicMin((unsigned int *)gBest, __float_as_uint(result));
}
