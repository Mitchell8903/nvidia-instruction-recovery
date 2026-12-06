// task: Stable iterative merge sort for long long integers
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long* d_data, int n) {
    // args:   d_data - pointer to device array of long long integers
    // bounds: 0 <= i < n for all valid indices i
    // launch: n should be a power of 2

    __shared__ long long s_data[32];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    s_data[tid] = d_data[gid];
    // Removed __syncthreads()

    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid >= stride) break;
        const int partner = tid + stride;
        if (partner < blockDim.x) {
            s_data[tid] = min(s_data[tid], s_data[partner]);
        }
        __syncthreads();
    }

    if (tid == 0) d_data[gid / blockDim.x * blockDim.x] = s_data[0];
}
