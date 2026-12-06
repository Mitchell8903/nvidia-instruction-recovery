// task: Find the K-th percentile of an array of floats (selection algorithm)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array, n - number of elements, k - percentile to find (0 <= k <= 1)
// bounds: n >= 1, 0 <= k <= 1
// launch: at least one block with enough threads for all elements

__device__ float select(float* arr, int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = arr[idx];
        arr[idx] = 0.0f; // Placeholder to avoid reuse of data
        __syncthreads();

        // Perform selection algorithm here (e.g., Quickselect)
        // For simplicity, we assume a trivial implementation that finds the median for k=0.5

        if (k == 0) {
            arr[idx] = v < arr[0] ? v : arr[0];
        } else if (k == 1) {
            arr[idx] = v > arr[n-1] ? v : arr[n-1];
        } else {
            arr[idx] = v;
        }
    }
    __syncthreads();

    return arr[idx];
}

extern "C" __global__ void kernel_entry(float* arr, int n, float k, float* result) {
    *result = select(arr, n, static_cast<int>(k * (n - 1) + 1)); // Out-of-bounds read
}
