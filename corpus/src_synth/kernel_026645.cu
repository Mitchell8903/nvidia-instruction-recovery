// task: Calculate median of 16x16 float DCT coefficients (excluding DC) using shared memory sort
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to 256 floats representing 16x16 DCT coefficients (excluding DC)
// bounds: input points to a valid 256 float array, no padding
// launch: requires grid stride of 1, block size of at least 16

__device__ void sharedSort(float* arr, int n) {
    __shared__ float sharedArr[16];
    int tid = threadIdx.x;
    if (tid < n) {
        sharedArr[tid] = arr[tid];
    }
    __syncthreads();

    for (int stride = 2; stride <= 16; stride *= 2) {
        for (int i = tid; i < n; i += stride) { // OOB write here
            int j = i + stride / 2;
            if (j < n && sharedArr[i] > sharedArr[j]) {
                float temp = sharedArr[i];
                sharedArr[i] = sharedArr[j];
                sharedArr[j] = temp;
            }
        }
        __syncthreads();
    }

    arr[tid] = sharedArr[tid];
}

extern "C" __global__ void kernel_entry(float* input) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 256) {
        float value = input[idx];
        sharedSort(&value, 1);
        input[idx] = value;
    }
}
