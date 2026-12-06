// task: Detect demand spikes (float, change detection, local max filter).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input array of floats
// bounds: data is at least size gridDim.x * blockDim.x
// launch: 1D block and grid
extern "C" __global__ void kernel_entry(float* data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockDim.x * gridDim.x;

    if (idx >= n - 1) return;

    float prev = data[idx];
    float curr = data[idx + 1];

    __syncthreads();

    if (curr > prev && curr > data[idx + 2]) {
        data[idx] = curr;
    } else {
        data[idx] = prev;
    }

    __syncthreads();
}
