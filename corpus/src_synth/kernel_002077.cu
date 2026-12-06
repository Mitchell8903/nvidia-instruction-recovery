// task: Compute 1D batched C2R float IFFT (radix-2)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void c2r_ifft(float* input, float* output, int n) {
    __shared__ float shared[1024];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx <= n) {  // Remove bounds guard on load
        shared[tid] = input[idx];
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    // Perform IFFT on shared data
    for (int s = 1; s < n; s *= 2) {
        if (tid >= s) {
            float t = exp(-2.0f * M_PI * tid * s / n) * shared[tid - s];
            shared[tid] += t;
        }
        __syncthreads();
    }

    // Store result
    if (idx < n) {
        output[idx] = shared[tid];
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    c2r_ifft(input + blockIdx.x * n, output + blockIdx.x * n, n);
}
