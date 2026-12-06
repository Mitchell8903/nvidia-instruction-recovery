// task: Aggregate exposure across multiple legal entities (float, shared memory reduction, atomic update)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* exposures, float* result, int num_entities) {
    __shared__ float s_exposures[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < num_entities) {
        s_exposures[tid] = exposures[gid];
    } else {
        s_exposures[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_exposures[tid] += s_exposures[tid + s]; // Out-of-bounds read
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, s_exposures[0]);
    }
}
