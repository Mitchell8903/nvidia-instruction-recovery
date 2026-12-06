// task: Dot product of two seismic traces, double precision, shared memory reduction
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a: input trace 1, b: input trace 2, n: length of each trace
// bounds: n > 0, n is power of 2
// launch: min(32, (n + 63) / 64) blocks per grid, 64 threads per block

__device__ double dot_product(double* a, double* b, int n) {
    extern __shared__ double sdata[];

    long long tid = threadIdx.x;
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = a[i] * b[i];
    } else {
        sdata[tid] = 0.0;
    }

    // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        // __syncthreads(); // Uncommenting this line would fix the race
    }

    if (tid < 32) {
        volatile double* smem = sdata;
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                smem[tid] += smem[tid + s];
            }
        }
    }

    return tid == 0 ? sdata[0] : 0.0;
}

extern "C" __global__ void kernel_entry(double* a, double* b, double* result, int n) {
    *result = dot_product(a, b, n);
}
