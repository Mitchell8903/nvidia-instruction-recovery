// task: Simpson's 3/8 Rule for float x times sine x (x*sin(x)) with global atomic sum with loop unrolling
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float f(float x) {
    return x * sinf(x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    extern __shared__ float sdata[];

    float sum = 0.0f;
    for (int i = tid; i < n; i += bsz * blockDim.y) {
        if (i >= n) break;
        float x = input[i];
        float fx = f(x);
        sum += fx;
    }

    sdata[tid] = sum;

    for (int s = bsz / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
