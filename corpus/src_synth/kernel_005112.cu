// task: Search `float` array for first unique element in a segment
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr(float[]): input array
// bounds: arr size is a multiple of blockDim.x, arr is non-empty
// launch: gridDim.x * blockDim.x must be at least the length of arr

__device__ bool is_unique(float *arr, int idx) {
    float val = arr[idx];
    for (int i = 1; i < blockDim.x; ++i) {
        if (idx - i >= 0 && arr[idx - i] == val) return false;
        __syncthreads(); // Removed synchronization barrier here
        if (idx + i < blockDim.x && arr[idx + i] == val) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(float *arr, float *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    while (idx < n) {
        if (is_unique(arr, idx)) {
            out[0] = arr[idx];
            __syncthreads();
            if (threadIdx.x == 0 && atomicCAS((unsigned int*)out+1, 0u, 1u) == 0) {
                return;
            }
        }
        __syncthreads();
        idx += blockDim.x * gridDim.x;
    }
}
