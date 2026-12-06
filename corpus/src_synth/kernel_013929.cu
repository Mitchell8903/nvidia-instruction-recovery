// task: Float 1D Auto-Correlation (FFT-based method)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input - pointer to input array, length - number of elements in the array
// bounds: length must be a power of 2
// launch: 1D grid with at least ceil(length / blockDim.x) blocks

extern "C" __global__ void kernel_entry(float* input, int length) {
    __shared__ float s_data[512];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < length) {
        s_data[tid] = input[idx];
    } else {
        s_data[tid] = 0.0f;
    }

    __syncthreads();

    // Perform FFT-based auto-correlation
    for (int stride = blockDim.x; stride >= 1; stride >>= 1) {
        int j = tid ^ stride;
        if (j < idx && j < length) {
            s_data[tid] += s_data[j];
        }
        __syncthreads();
    }

    if (tid == 0) {
        input[blockIdx.x + 1] = s_data[0]; // Out-of-bounds write
    }
}
