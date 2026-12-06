// task: Vector suffix sum inclusive (B[i]=sum_{j>=i} A[j]) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A [input array], B [output array]
// bounds: A and B are of equal length N, where N > 0
// launch: Grid size is 1, block size is (N+255)/256 to cover all elements

__device__ float shared_sum[256];

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    B[i] = sdata[0]; // Removed the atomic write
}
