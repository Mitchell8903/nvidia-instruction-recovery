// task: Warp-level maximum finding for point attribute (float, `__shfl_down_sync`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, const float *input, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    float max_val = input[idx];
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        float neighbor_max = __shfl_down_sync(0xFFFFFFFF, max_val, offset);
        if (neighbor_max > max_val) {
            max_val = neighbor_max;
        }
    }

    int tid = threadIdx.x % warpSize;
    extern __shared__ float sdata[];
    sdata[tid] = max_val; // WAW race here: multiple threads write to the same address
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
