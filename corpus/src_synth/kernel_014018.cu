// task: Float 1D Peak finding (local maxima)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input array of floats
// bounds: data size is a power of 2, at least 2 elements
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* data) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int size = gridDim.x * blockDim.x;

    if (index == 0 || index >= size - 1) {
        return;
    }

    float left = data[index - 1];
    float mid = data[index];
    float right = data[index + 1];

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    if (mid > left && mid > right) {
        data[index] = mid; // Mark as peak
    }
}
