// task: Romberg Integration (first Richardson step) for float Lorentzian function (1/(1+x^2)) with per-block partial sums to global memory with explicit L1 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of points, in - input array, out - output array
// bounds: N is power of 2, N >= 8
// launch: grid-stride loop, 1D block, shared memory size depends on block size

__device__ float lorentzian(float x) {
    return 1.0f / (1.0f + x * x);
}

extern "C" __global__ void kernel_entry(int N, const float* in, float* out) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gidx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (gidx < N / 2) {
        sdata[tid] = lorentzian(in[gidx]);
    } else {
        sdata[tid] = 0.0f; // Padding to avoid bank conflicts
    }

    // Grid-stride loop for partial sums with L1 cache hints
    int stride = blockDim.x * 2;
    while (stride < N / 2) {
        if ((gidx & (stride - 1)) == 0) {
            sdata[tid] += sdata[tid + stride / 2];
        }
        // Removed __syncthreads() here
        stride *= 2;
    }

    // Write result to global memory
    if (tid == 0) {
        out[bid] = sdata[0];
    }
}
