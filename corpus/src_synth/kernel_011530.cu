// task: Reduction to find approximate median of 1D float array (e.g., using histogram)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to the input array, n: number of elements in the array
// bounds: n > 0, input array is on device
// launch: 1D grid with threads equal to or greater than n

__device__ float median(float* arr, int n) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        shared[tid] = arr[i];
    } else {
        shared[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    float total_sum = shared[0];

    if (n % 2 == 0) {
        return (shared[(n / 2) - 1] + shared[n / 2]) / 2.0f;
    } else {
        return shared[n / 2];
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    *output = median(input, n);
}
