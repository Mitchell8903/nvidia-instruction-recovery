// task: Compute 1D C2R float IFFT with shared memory for complex input stages
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x[] - input complex float array (in-place)
// bounds: n is a power of 2
// launch: n >= warpSize, threads per block must be power of 2

__device__ void complex_mul(float* a, const float* b) {
    float ar = a[0], ai = a[1];
    float br = b[0], bi = b[1];
    a[0] = ar * br - ai * bi;
    a[1] = ar * bi + ai * br;
}

__device__ void complex_add(float* a, const float* b) {
    a[0] += b[0];
    a[1] += b[1];
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    if (i < n / 2) {
        shared[tid * 2] = x[i * 2];
        shared[tid * 2 + 1] = x[i * 2 + 1];
    }
    __syncthreads();

    int stride = blockDim.x;
    while (stride > warpSize) {
        if (tid < stride / 2) {
            complex_mul(&shared[tid * 2], &shared[(tid + stride / 2) * 2]);
            complex_add(&shared[tid * 2], &shared[(tid + stride / 2) * 2 + 1]);
        }
        __syncthreads();
        if (tid < stride / 2) {
            shared[tid * 2] = 0;
            shared[tid * 2 + 1] = 0;
        }
        __syncthreads();
        stride /= 2;
    }

    // Write back to global memory
    if (i < n / 2) {
        x[i * 2] = shared[tid * 2];
        x[i * 2 + 1] = shared[tid * 2 + 1];
    }
}
