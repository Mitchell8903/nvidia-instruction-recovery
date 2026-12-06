// task: Batched conversion of N 16-element float arrays to 4x4 HTMs and transpose (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to the input data array (N x 16 floats)
// bounds: N >= 0, each element of input_data is a float
// launch: gridDim.x * blockDim.x >= N

__device__ void transpose4x4(float* mat) {
    for (int i = 1; i < 4; ++i) {
        for (int j = 0; j < i; ++j) {
            float t = mat[i * 4 + j];
            mat[i * 4 + j] = mat[j * 4 + i]; // Remove __syncthreads()
            mat[j * 4 + i] = t;
        }
    }
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        transpose4x4(&input_data[idx * 16]);
        for (int i = 0; i < 16; ++i) {
            output_data[idx * 16 + i] = input_data[idx * 16 + i];
        }
    }
}
