// task: Compute mean and variance for Instance Norm (float, block-level reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input data, N - number of elements, sharedMem - pointer to shared memory buffer
// bounds: N > 0
// launch: blockDim.x * gridDim.x >= N
extern "C" __global__ void kernel_entry(float* x, int N, float* mean, float* var) {
    extern __shared__ float sdata[];

    // Initialize shared memory for partial sums and squares
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        sdata[tid] = x[i];
    } else {
        sdata[tid] = 0.0f;
    }

    // Perform block-level reduction to compute sum and square sum
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Compute global sum and square sum
    float blockSum = sdata[0];
    float blockSquareSum = 0.0f;
    for (unsigned int i = blockIdx.x * blockDim.x; i < N; i += blockDim.x) {
        if (i + threadIdx.x < N) {
            blockSquareSum += x[i] * x[i];
        }
    }

    // Reduce block sums to compute overall sum and square sum
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            blockSum += blockSquareSum;
        }
    }

    // Write global sum and square sum to shared memory
    if (tid == 0) {
        sdata[0] = blockSum;
        sdata[1] = blockSquareSum;
    }
    __syncthreads();

    // Compute mean and variance
    *mean = sdata[0] / N;
    *var = (sdata[1] - sdata[0] * sdata[0] / N) / N;
}
