// task: Compute dot product of two vectors (v.w) for DIIS or residual calculations, warp-level reduction, double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* v, double* w, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Warp-level reduction for dot product
    double sum = 0.0;
    while (i < n) {
        sum += v[i] * w[i];
        i += blockDim.x * gridDim.x;
    }

    __shared__ double sdata[32];
    int sidx = tid % warpSize;
    sdata[sidx] = sum;  // Vulnerable: non-atomic write

    for (int s = warpSize / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (sidx < s) {
            sdata[sidx] += sdata[sidx + s];
        }
    }

    __syncthreads();
    if (tid == 0) {
        v[blockIdx.x] = sdata[0];  // Vulnerable: non-atomic write
    }
}
