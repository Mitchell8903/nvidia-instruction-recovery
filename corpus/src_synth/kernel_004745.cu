// task: Sort `float` array with a fixed-size local merge sort per thread block (N=1024)
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr - input array to sort, n - number of elements in the array
// bounds: n must be a multiple of 1024
// launch: grid size * block size must be at least n / 1024

__device__ void merge(float* localArr, int* indices, int len) {
    for (int i = 0; i < len; ++i) {
        for (int j = i + 1; j < len; ++j) {
            if (localArr[indices[i]] > localArr[indices[j]]) {
                int temp = indices[i];
                indices[i] = indices[j];
                indices[j] = temp;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(float* arr, float* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int n = gridDim.x * blockDim.x;

    __shared__ float localArr[1024];
    __shared__ int indices[1024];

    // Initialize shared memory
    for (int i = tid; i < 1024; ++i) {
        indices[i] = bid * 1024 + i;
        if (tid + bid * 1024 < n) {
            localArr[i] = arr[tid + bid * 1024];
        } else {
            localArr[i] = __int_as_float(0x7f800000); // NaN
        }
    }
    __syncthreads();

    merge(localArr, indices, 1024);

    // Write sorted subarray back to global memory
    for (int i = tid; i < 1024; ++i) {
        if (indices[i] < n) {
            output[indices[i]] = localArr[i];
        }
    }
}
