// task: Gather elements from a float vector using an index array (C[i]=A[idx[i]])
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, float* A, int* idx, int N) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= N) return;

    __shared__ int s_idx;
    s_idx = idx[gid];
    // Remove the syncthreads() here
    C[gid] = A[s_idx];  // Race condition: read before write
}
