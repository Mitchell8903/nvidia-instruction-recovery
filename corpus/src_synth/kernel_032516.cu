// task: Energy contributions reduction (double, warp-level sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   energies[] - input energy values; size n
// bounds: n > 0
// launch: grid stride loop with warp synchronization

extern "C" __global__ void kernel_entry(double* energies, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        sum += energies[i];
    }

    __shared__ double shared_sum[32];
    int tid = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    shared_sum[tid] = sum;
    __syncthreads();

    for (int s = warpSize / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (wid == 0 && tid == 0) {
        atomicAdd(energies, shared_sum[0]);
    }
}
