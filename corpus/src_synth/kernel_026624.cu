// task: Compute mean of LL subband for 16x16 wHash and binarize coefficients
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of coefficients, size: number of elements in input
// bounds: size must be a multiple of 256 (to fit in shared memory)
// launch: gridDim.x * blockDim.x should be equal to size

__device__ float mean(float* data, int count) {
    extern __shared__ float s_data[];
    int tid = threadIdx.x;
    s_data[tid] = 0.0f;

    for (int i = tid; i < count; i += blockDim.x * gridDim.x) {
        s_data[tid] += data[i];
    }

    // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    return tid == 0 ? s_data[0] / count : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        output[idx] = input[idx] > mean(input, size) ? 1.0f : 0.0f;
    }
}
