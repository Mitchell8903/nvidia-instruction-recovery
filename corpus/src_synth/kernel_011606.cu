// task: Reduction to compute the sum of reciprocals of a float array
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input array of floats, n: Number of elements in the array
// bounds: n > 0, input[i] != 0 for all i
// launch: Grid size and block size must be such that gridDim.x * blockDim.x >= n

__device__ float reciprocal(float x) {
    return 1.0f / x;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float s_data[256];
    float temp = 0.0f;

    if (i < n) {
        temp += reciprocal(input[i]);
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        // Removed the __syncthreads() here
        if (tid < s) {
            temp += __shfl_down_sync(0xFFFFFFFF, temp, s);
        }
    }

    if (tid == 0) {
        s_data[blockIdx.x] = temp;
    }

    __syncthreads();

    if (blockIdx.x == 0) {
        float sum = 0.0f;
        for (int j = 0; j < blockDim.x / 256; ++j) {
            sum += s_data[j];
        }
        output[0] = sum;
    }
}
