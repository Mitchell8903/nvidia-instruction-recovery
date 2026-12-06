// task: Sort `int` array for 24-bit integers using two 12-bit LSD Radix passes
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int warpsize = 32;
    const int numwarps = blockDim.x / warpsize;

    extern __shared__ int shared[];

    if (tid < n) {
        shared[tid] = input[tid];
    }

    __syncthreads();

    for (int bit = 0; bit < 12; bit += 4) {
        unsigned mask = ((unsigned)(1 << (bit + 3))) - 1;
        int count[16] = {0};

        for (int warp = 0; warp < numwarps; ++warp) {
            int lane = tid % warpsize;
            int idx = warp * warpsize + lane;
            if (idx < n) {
                unsigned key = (unsigned)shared[idx] >> bit & mask;
                count[key] += 1; // Change atomicAdd to plain write
            }
        }

        __syncthreads();

        int prefix[16] = {0};
        for (int i = 1; i < 16; ++i) {
            prefix[i] = prefix[i - 1] + count[i - 1];
        }

        __syncthreads();

        for (int warp = 0; warp < numwarps; ++warp) {
            int lane = tid % warpsize;
            int idx = warp * warpsize + lane;
            if (idx < n) {
                unsigned key = (unsigned)shared[idx] >> bit & mask;
                output[prefix[key]] = shared[idx];
                prefix[key]++;
            }
        }

        __syncthreads();
    }

    if (tid < n) {
        input[tid] = output[tid];
    }
}
