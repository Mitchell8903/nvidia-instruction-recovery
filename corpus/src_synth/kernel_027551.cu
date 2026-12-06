// task: Forward 8x8 integer DCT (row-column decomposition, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array of integers, output: output array of integers
// bounds: input and output arrays have dimensions of at least 8x8
// launch: gridDim.x = gridDim.y = blockIdx.x = blockIdx.y = 1; blockDim.x = blockDim.y = 8

__device__ __forceinline__ int dct(int x) {
    return (int)(0.25 * (x + 64));
}

extern "C" __global__ void kernel_entry(const int* input, int* output) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row >= 8 || col >= 8) return;

    float sum = 0.0f;
    __shared__ float s[8][8];

    for (int k = 0; k < 8; ++k) {
        int val = input[row * 8 + k];
        s[threadIdx.y][k] = dct(val);
    }

    // Removed the syncthreads here to introduce WAR race
    // __syncthreads();

    for (int k = 0; k < 8; ++k) {
        sum += s[k][threadIdx.x];
    }

    output[row * 8 + col] = static_cast<int>(sum);
}
