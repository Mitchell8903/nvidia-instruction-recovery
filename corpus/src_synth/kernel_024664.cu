// task: Warp-level reduction of vector dot product for double.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double warp_reduce(double val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const double* a, const double* b, double* result, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long idx = static_cast<long long>(tid) * 2;

    if (idx >= n || idx + 1 >= n) return; // Bounds check

    __shared__ double shared[32];

    if (tid < 32) {
        shared[tid] = a[idx] * b[idx];
        shared[tid + 16] = a[idx + 1] * b[idx + 1];
    }

    // Remove the synchronization barrier
    for (int s = warpSize / 4; s > 0; s /= 2) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    double sum = warp_reduce(shared[tid]);
    
    if (tid == 0) {
        atomicAdd(result, sum);
    }
}
