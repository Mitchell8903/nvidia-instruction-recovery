// task: 2D Acoustic FDM 9-point stencil, single precision, shared memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* output - output array
//         const float* input - input array
//         int width - width of the grid
//         int height - height of the grid
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + 255) / 256, (height + 31) / 32

__device__ float applyStencil(const float* input, int idx, int width) {
    return (
        input[idx - width - 1] +
        input[idx - width    ] +
        input[idx - width + 1] +
        input[idx - 1         ] +
        input[idx             ] +
        input[idx + 1         ] +
        input[idx + width - 1] +
        input[idx + width    ] +
        input[idx + width + 1]
    ) / 9.0f;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        long long idx = y * width + x;
        output[idx] = applyStencil(input, idx, width);
    }
}
