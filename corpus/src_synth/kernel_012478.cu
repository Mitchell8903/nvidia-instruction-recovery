// task: Compute sum of all non-zero elements in sparse matrix (CSR, float, reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data (float): csr values array
// bounds: data is a valid CSR matrix with n non-zero elements
// launch: grid stride loop with block size of 256

extern "C" __global__ void kernel_entry(const float* data, int n, float* sum) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = data[i];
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

    if (tid == 0) {
        atomicAdd(sum, sdata[0]);
    }
}
