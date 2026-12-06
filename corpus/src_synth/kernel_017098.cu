// task: Generate start/end indices for sorted Morton codes (int array, parallel prefix sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: int* - input array of Morton codes
//         output: int* - output array to store start and end indices
// bounds: input size is a power of 2, launch grid and block sizes match input size
// launch: kernel must be launched with the same number of threads as elements in the input array

__device__ __forceinline__ void exclusive_scan(int* data, int* temp, int idx) {
    if (idx >= 1) {
        temp[idx] = data[idx - 1];
    } else {
        temp[idx] = 0;
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(int* input, int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = gridDim.x * blockDim.x;

    if (idx >= n) return;

    int start_idx = 0;
    int end_idx = 0;

    for (int i = 1; i <= idx; ++i) {
        if (input[idx] > input[i - 1]) {
            start_idx++;
        }
    }

    for (int i = n - 2; i >= idx; --i) {
        if (input[idx] < input[i + 1]) {
            end_idx++;
        }
    }

    output[idx * 2] = start_idx;
    output[idx * 2 + 1] = end_idx;
}
