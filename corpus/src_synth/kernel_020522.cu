// task: Compute center of mass for a molecule or fragment, warp-level reduction, double precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: positions (double*), m: masses (double*), n: number of atoms (int)
// bounds: n > 0, x and m are valid pointers for at least n elements each
// launch: min blockDim.x = warpSize

__device__ double reduceWarp(double a, double b) {
    return __hadd(a, b);
}

extern "C" __global__ void kernel_entry(const double* x, const double* m, double* cm, int n) {
    extern __shared__ double sdata[];

    long long tid = threadIdx.x;
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    double px = 0.0, py = 0.0, pz = 0.0, pm = 0.0;

    while (i < n) {
        px += x[i];
        py += x[n + i];
        pz += x[2 * n + i];
        pm += m[i];
        i += blockDim.x;
    }

    sdata[tid] = px;
    __syncthreads();
    for (long long s = blockDim.x / 2; s > warpSize; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid < warpSize)
        px = sdata[tid];

    sdata[tid] = py;
    __syncthreads();
    for (long long s = blockDim.x / 2; s > warpSize; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid < warpSize)
        py = sdata[tid];

    sdata[tid] = pz;
    __syncthreads();
    for (long long s = blockDim.x / 2; s > warpSize; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid < warpSize)
        pz = sdata[tid];

    sdata[tid] = pm;
    __syncthreads();
    for (long long s = blockDim.x / 2; s > warpSize; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid < warpSize)
        pm = sdata[tid];

    __syncthreads();

    if (tid == 0) {
        cm[blockIdx.x * 4] = px / pm;
        cm[blockIdx.x * 4 + 1] = py / pm;
        cm[blockIdx.x * 4 + 2] = pz / pm;
        cm[blockIdx.x * 4 + 3] = pm;
    }
}
