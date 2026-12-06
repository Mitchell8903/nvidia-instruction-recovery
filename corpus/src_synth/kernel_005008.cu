// task: Find first local maxima in a 1D `float` array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input float array
// bounds: grid size must be at least equal to block size
// launch: (blockSize, 1, 1)
extern "C" __global__ void kernel_entry(float* data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = gridDim.x * blockDim.x;

    if (idx >= n - 1) return; // Bounds check

    __shared__ float s_data[256];
    s_data[threadIdx.x] = data[idx];
    s_data[threadIdx.x + blockDim.x / 2] = data[idx + blockDim.x / 2];
    __syncthreads();

    if (threadIdx.x < blockDim.x / 2) {
        int condition = (threadIdx.x % 2 == 0); // Divergent branch
        if (condition) { __syncthreads(); }
        if (s_data[threadIdx.x] >= s_data[threadIdx.x + blockDim.x / 2]) {
            data[idx] = s_data[threadIdx.x];
        } else {
            data[idx] = s_data[threadIdx.x + blockDim.x / 2];
        }
    }
}
