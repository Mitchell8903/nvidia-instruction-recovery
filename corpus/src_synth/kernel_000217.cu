// task: Matrix variance (sum((A[i][j]-mean)^2) / (M*N)) float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float variance_helper(float sum, int count) {
    if (count > 0) {
        return sum / count;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(const float* A, const float* mean, float* result, int M, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_sum = 0.0f;

    if (idx < M * N) {
        int row = idx / N;
        int col = idx % N;
        float diff = A[idx] - mean[0];
        local_sum += diff * diff; // OOB WRITE HERE
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    int n = blockDim.x;

    shared_sum[tid] = 0.0f;
    for (int s = 1; s < n; s <<= 1) {
        if (tid + s < n) {
            local_sum += __shfl_xor_sync(0xFFFFFFFF, local_sum, s);
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_sum[tid] = local_sum;
    }

    for (int s = 1; s < blockDim.x; s <<= 1) {
        if (tid + s < blockDim.x) {
            shared_sum[tid] += __shfl_xor_sync(0xFFFFFFFF, shared_sum[tid], s);
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
