// task: Compute total path cost by summing segment costs (float, Cooperative Group reduction).
// injection_type: safe

#include <cuda_runtime.h>

// args:   segments: float array of segment costs, num_segments: int number of segments
// bounds: segments is accessible within [0, num_segments-1]
// launch: each thread processes one segment cost

extern "C" __global__ void kernel_entry(float* segments, int num_segments, float* total_cost) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < num_segments) {
        sdata[tid] = segments[i];
    } else {
        sdata[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(total_cost, sdata[0]);
    }
}
