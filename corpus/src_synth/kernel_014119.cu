// task: 1D forward Haar DWT on double data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input data array, size: Length of the input array, stride: Stride between elements in memory, output: Output data array
// bounds: input and output arrays are properly allocated and accessible
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(double* input, int size, double* output, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Perform Haar DWT transform
    while (size > 1) {
        int j = idx / 2;
        if (idx % 2 == 0) {
            output[j * stride] = input[idx * stride] + input[(idx + 1) * stride];
            output[(j + size / 2) * stride] = input[idx * stride] - input[(idx + 1) * stride];
        }
        if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // Injected barrier divergence
        idx >>= 1;
        size >>= 1;
    }

    // Copy the final result to the output array
    output[idx * stride] = input[idx * stride];
}
