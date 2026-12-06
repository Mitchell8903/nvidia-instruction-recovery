// task: Sort `int` array using a hybrid Counting Sort for small values and Radix Sort for large values
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_input - input array to sort, d_output - output sorted array, N - number of elements in the array, max_val - maximum possible value in the array
// bounds: N > 0, d_input and d_output are allocated with at least N elements
// launch: CUDA_LAUNCH_CONFIG

__device__ int countSort(int *input, int *output, int start, int end, int max_val) {
    __shared__ int count[256];
    for (int i = 0; i < 256; ++i) {
        count[i] = 0;
    }
    __syncthreads();

    for (int i = start; i <= end; ++i) {
        atomicAdd(&count[input[i]], 1);
    }
    __syncthreads();

    for (int i = 1; i < 256; ++i) {
        count[i] += count[i - 1];
    }
    __syncthreads();

    for (int i = end; i >= start; --i) {
        output[count[input[i]] - 1] = input[i];
        atomicSub(&count[input[i]], 1);
    }

    return 0;
}

__device__ int radixSort(int *input, int *output, int start, int end, int max_val) {
    __shared__ int count[256];
    for (int i = 0; i < 256; ++i) {
        count[i] = 0;
    }
    __syncthreads();

    int divisor = 1;
    while ((max_val / divisor) > 0) {
        for (int i = start; i <= end; ++i) {
            atomicAdd(&count[(input[i] / divisor) % 256], 1);
        }
        __syncthreads();

        for (int i = 1; i < 256; ++i) {
            count[i] += count[i - 1];
        }
        __syncthreads();

        for (int i = end; i >= start; --i) {
            output[count[(input[i] / divisor) % 256] - 1] = input[i];
            atomicSub(&count[(input[i] / divisor) % 256], 1);
        }

        __syncthreads();
        int* temp = input;
        input = output;
        output = temp;
        divisor *= 256;
    }

    return 0;
}

extern "C" __global__ void kernel_entry(int *d_input, int *d_output, int N, int max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        d_output[idx] = d_input[idx];
    }

    __syncthreads();

    if (max_val <= 256) {
        countSort(d_input, d_output, 0, N - 1, max_val);
    } else {
        radixSort(d_input, d_output, 0, N - 1, max_val);
    }
}
