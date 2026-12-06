// task: Count occurrences of a specific float value in an array (approximate comparison)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input array, target - target value to count, n - number of elements
// bounds: 0 <= n
// launch: grid-stride loop with dynamic shared memory

__device__ float approx_equal(float a, float b) {
    return fabs(a - b) < 1e-6f;
}

extern "C" __global__ void kernel_entry(float* arr, float target, int n, int* result) {
    extern __shared__ float s_data[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        s_data[tid] = approx_equal(arr[i], target);
    } else {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    // Reduce in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(result, int(s_data[0]));
    }
}
