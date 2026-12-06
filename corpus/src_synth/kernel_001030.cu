// task: Global sum reduction, float32, using shared memory and warp-level primitives.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    __shared__ float sdata[256];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = (i < n) ? input[i] : 0.0f;

    for (int s = blockDim.x / 2; s > 31; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid <= 31) {
        if (threadIdx.x + 32 < blockDim.x) {
            sdata[tid] += sdata[tid + 32];
        }

        if (tid <= 16) {
            sdata[tid] += sdata[tid + 16];
            if (tid <= 8) {
                sdata[tid] += sdata[tid + 8];
                if (tid <= 4) {
                    sdata[tid] += sdata[tid + 4];
                    if (tid <= 2) {
                        sdata[tid] += sdata[tid + 2];
                        if (tid <= 1) {
                            sdata[tid] += sdata[tid + 1];
                        }
                    }
                }
            }
        }
    }

    __syncthreads(); // Missing sync

    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
