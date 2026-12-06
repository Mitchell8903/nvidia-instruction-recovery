// task: 1D Stationary Wavelet Transform (SWT) level 1 decomposition (Haar, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input signal, length: number of elements in input, output: wavelet coefficients, scratch: temporary storage
// bounds: length is even and positive
// launch: gridDim.x * blockDim.x >= length / 2

extern "C" __global__ void kernel_entry(float* input, float* output, float* scratch, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    if (idx < length / 2) {
        int j = 2 * idx;
        output[idx] = input[j] + input[j + 1];
        scratch[idx] = input[j] - input[j + 1];
    }

    __syncthreads();

    if (idx < length / 4) {
        int k = 4 * idx;
        if (threadIdx.x % 2 == 0) {
            output[idx] = output[k] + output[k + 2];
            scratch[idx] = output[k] - output[k + 2];
        }
    }

    __syncthreads();

    for (int step = 8; step <= length / 2; step *= 2) {
        if (idx < length / step) {
            int l = step * idx;
            if (threadIdx.x % 4 == 0) {
                output[idx] = output[l] + output[l + step / 2];
                scratch[idx] = output[l] - output[l + step / 2];
            }
        }

        __syncthreads();
    }
}
