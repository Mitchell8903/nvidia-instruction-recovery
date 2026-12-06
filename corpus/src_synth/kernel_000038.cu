// task: Vector sum reduction (sum(A[i])) double
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of doubles, N - number of elements in A
// bounds: N > 0
// launch: grid stride loop, shared memory used for reduction

__device__ double warp_reduce(double* sdata, int tid) {
    if (tid < 32) sdata[tid] += sdata[tid + 32];
    __syncthreads();
    if (tid < 16) sdata[tid] += sdata[tid + 16];
    __syncthreads();
    if (tid < 8) sdata[tid] += sdata[tid + 8];
    __syncthreads();
    if (tid < 4) sdata[tid] += sdata[tid + 4];
    __syncthreads();
    if (tid < 2) sdata[tid] += sdata[tid + 2];
    __syncthreads();
    if (tid == 0) return sdata[0];
}

__device__ double block_reduce(double* sdata, int tid) {
    if (tid % 32 == 0) sdata[tid / 32] = warp_reduce(sdata + tid, tid);
    __syncthreads();
    if (tid < 32) return sdata[0];
}

extern "C" __global__ void kernel_entry(const double* A, double* result, int N) {
    extern __shared__ double sdata[];
    
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;
    const int grid_stride = num_threads * gridDim.x;

    double sum = 0.0;
    for (int i = tid; i < N; i += grid_stride) {
        sum += A[i];
    }

    sdata[tid] = sum;
    __syncthreads();

    result[bid] = block_reduce(sdata, tid);
}
