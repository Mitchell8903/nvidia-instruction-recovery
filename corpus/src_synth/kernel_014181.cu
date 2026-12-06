// task: 1D forward Haar DWT with output to global memory (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input array, length: number of elements in input array
// bounds: length must be a power of 2
// launch: grid size should be at least 1 and block size should be at most half the length

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Initialize shared memory
    __shared__ float s_data[256];
    s_data[threadIdx.x] = input[idx];  // Original line: s_data[threadIdx.x] = input[idx];
    __syncthreads();

    for (int stride = 1; stride < length; stride *= 2) {
        int j = idx ^ (stride << 1);
        if (j >= length) return;
        float sum = s_data[threadIdx.x] + s_data[j];  // Original line: float sum = s_data[threadIdx.x] + s_data[j];
        float diff = s_data[threadIdx.x] - s_data[j];  // Original line: float diff = s_data[threadIdx.x] - s_data[j];
        s_data[threadIdx.x] = sum * 0.5f;
        s_data[j] = diff * 0.5f;
        __syncthreads();
    }

    output[idx] = s_data[threadIdx.x];
}
