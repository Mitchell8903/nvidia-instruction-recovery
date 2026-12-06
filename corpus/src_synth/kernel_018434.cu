// task: Instance Normalization (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: input tensor, nx: number of elements per instance, ny: number of instances
// bounds: 0 <= i < ny * nx
// launch: 1 block per instance, blockDim.x = nx

__device__ float compute_mean(float* x, int nx) {
    __shared__ float s_sums[256];
    int tid = threadIdx.x;
    s_sums[tid] = 0.0f;
    
    for (int i = tid; i < nx; i += blockDim.x) {
        s_sums[tid] += x[i];
    }
    
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            s_sums[tid] += s_sums[tid + s];
        }
        __syncthreads();
    }
    
    float mean = s_sums[0] / nx;
    return mean;
}

__device__ float compute_variance(float* x, int nx, float mean) {
    __shared__ float s_sums[256];
    int tid = threadIdx.x;
    s_sums[tid] = 0.0f;
    
    for (int i = tid; i < nx; i += blockDim.x) {
        float diff = x[i] - mean;
        s_sums[tid] += diff * diff;
    }
    
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            s_sums[tid] += s_sums[tid + s];
        }
        __syncthreads();
    }
    
    float variance = s_sums[0] / nx;
    return variance;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int nx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx) return;
    
    float mean = compute_mean(x, nx);
    float var = compute_variance(x, nx, mean);
    float eps = 1e-5f;
    
    if (threadIdx.x == 0) { // Divergent thread
        __syncthreads(); // Barrier-divergent bug here
    }
    
    y[i] = (x[i] - mean) / sqrt(var + eps);
}
