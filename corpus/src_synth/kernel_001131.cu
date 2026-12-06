// task: Reduce-scatter operation (segment-wise sum), float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* segments, int num_elements) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float sdata[256];

    if (gid < num_elements) {
        sdata[tid] = input[gid];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && gid + tid < num_elements) {
            sdata[tid] += sdata[tid + s];
        }
    }

    __syncthreads();

    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
