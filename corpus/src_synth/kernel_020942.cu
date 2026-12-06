// task: Downsampling 2D (nearest neighbor)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array, output: output array, widthIn: width of input, heightIn: height of input, widthOut: width of output, heightOut: height of output
// bounds: 0 <= x < widthIn, 0 <= y < heightIn
// launch: (widthOut + blockDim.x - 1) / blockDim.x, (heightOut + blockDim.y - 1) / blockDim.y

__device__ float2 getNearestNeighbor(float* input, int widthIn, int heightIn, int x, int y) {
    int ix = min(max(x * widthIn / blockDim.x, 0), widthIn - 1);
    int iy = min(max(y * heightIn / blockDim.y, 0), heightIn - 1);
    return make_float2(input[iy * widthIn + ix], input[(iy + 1) * widthIn + ix]);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int widthIn, int heightIn, int widthOut, int heightOut) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < widthOut && y < heightOut) {
        float2 nearest = getNearestNeighbor(input, widthIn, heightIn, x, y);
        output[y * widthOut + x] = nearest.x;
    }
}
