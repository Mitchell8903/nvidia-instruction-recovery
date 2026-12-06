// task: Vector reduce by maximum absolute value (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float max_abs(float a, float b) {
    return fabsf(a) > fabsf(b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float shared[];
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    int num_threads = blockDim.x * gridDim.x;

    // Load data into shared memory
    if (tid < n) {
        shared[threadIdx.x] = fabsf(input[tid]);
    }
    // Removed __syncthreads()

    // Reduce within shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] = max_abs(shared[threadIdx.x], shared[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared[0];
    }
}
