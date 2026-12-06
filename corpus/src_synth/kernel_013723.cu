// task: OSEM update, float, with image domain upper bound constraint
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image, out: output image, dimX: width, dimY: height, upperBound: maximum pixel value
// bounds: dimX > 0, dimY > 0, 0 <= in[i] <= upperBound for all i, 0 <= out[i] <= upperBound for all i
// launch: (dimX + 255) / 256, (dimY + 255) / 256

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int dimX, int dimY, float upperBound) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < dimX && y < dimY) {
        const int idx = y * dimX + x;
        out[idx] = clamp(in[idx], 0.0f, upperBound); // Out-of-bounds write: out[idx + 1]
    }
}
