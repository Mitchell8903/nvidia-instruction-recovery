// task: Reduction sum along a dimension for float32
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input array to reduce
// bounds: 0 <= idx < width * height, width > 0, height > 0
// launch: block size (x) = 256, y = any, z = any

__device__ float warp_reduce(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* data, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float sum = 0.0f;
    for (int i = idx; i < width * height; i += blockDim.x * gridDim.x) {
        sum += data[i];
    }
    sum = warp_reduce(sum);
    __syncthreads();

    if (threadIdx.x == 0 && blockIdx.x < height) {
        output[blockIdx.x] = sum; // oob_write: write to output[blockIdx.x + 1]
    }
}
