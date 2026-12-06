// task: Layer normalization backward pass for float32 (gamma/beta gradients)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   y (output), dy (input gradient), x (input data), mean (mean of x), var (variance of x), gamma (scale factor), beta (shift factor), N (number of elements)
// bounds: None, assumes well-behaved inputs
// launch: (N + 255) / 256 threads per block

extern "C" __global__ void kernel_entry(float* y, float* dy, const float* x, const float* mean, const float* var, const float* gamma, const float* beta, int N) {
    extern __shared__ float sdata[];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long i = tid;

    if (i < N) {
        float x_val = x[i];
        float dy_val = dy[i];
        float delta_y = dy_val * gamma[0] / sqrt(var[0]);
        sdata[tid] = delta_y; // Removed __syncthreads() here
        if (tid < 256) {
            for (int s = blockDim.x / 2; s > 32; s >>= 1) {
                if (tid < s)
                    sdata[tid] += sdata[tid + s];
                __syncthreads();
            }
            if (tid < 32) {
                if (blockDim.x >= 64) sdata[tid] += sdata[tid + 32];
                if (blockDim.x >= 32) sdata[tid] += sdata[tid + 16];
                if (blockDim.x >= 16) sdata[tid] += sdata[tid + 8];
                if (blockDim.x >= 8) sdata[tid] += sdata[tid + 4];
                if (blockDim.x >= 4) sdata[tid] += sdata[tid + 2];
                if (blockDim.x >= 2) sdata[tid] += sdata[tid + 1];
            }
        }

        if (tid == 0) {
            y[blockIdx.x * blockDim.x] = sdata[0] / N;
        }
    }
}
