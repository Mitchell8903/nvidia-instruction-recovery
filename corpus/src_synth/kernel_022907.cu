// task: Apply clamping boundary conditions (float) to only positive dimensions.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input/output array of floats, dim1: size of first dimension, dim2: size of second dimension
// bounds: 0 <= dim1, 0 <= dim2
// launch: (dim1 + blockDim.x - 1) / blockDim.x blocks in x, (dim2 + blockDim.y - 1) / blockDim.y blocks in y

__device__ float clamp(float value) {
    return value < 0.0f ? 0.0f : value;
}

extern "C" __global__ void kernel_entry(float* data, int dim1, int dim2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim1 * dim2) return;

    int x = idx / dim2;
    int y = idx % dim2;

    if (x >= 0 && x < dim1 && y >= 0 && y < dim2) {
        data[idx] = clamp(data[idx]);
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
