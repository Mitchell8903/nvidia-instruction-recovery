// task: Perform element-wise floor function (float, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input and output float array
// bounds: data is a valid pointer with at least N elements
// launch: 1D grid-stride loop over N elements

__device__ __forceinline__
float floorf_device(float x) {
    return floorf(x);
}

extern "C" __global__ void kernel_entry(float* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __syncthreads(); // Remove this barrier
    data[idx] = floorf_device(data[idx]);
}
