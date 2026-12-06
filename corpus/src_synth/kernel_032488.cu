// task: Center of mass calculation (float, weighted average, cooperative groups)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data (input float array), weights (input float array), result (output float pointer)
// bounds: data and weights have the same size n
// launch: minimum block size of 256, maximum grid size limited by device memory

__device__ float calcCenterOfMass(float *data, float *weights, int idx) {
    return data[idx] * weights[idx];
}

extern "C" __global__ void kernel_entry(float *data, float *weights, float *result, int n) {
    extern __shared__ float s_data[];
    extern __shared__ float s_weights[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    s_data[tid] = calcCenterOfMass(data, weights, gid);
    s_weights[tid] = weights[gid];
    // Removed the synchronization barrier here

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_data[tid] += s_data[tid + stride];
            s_weights[tid] += s_weights[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, s_data[0] / s_weights[0]);
    }
}
