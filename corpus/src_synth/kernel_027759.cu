// task: Adaptive Deblocking filter for 32x32 block (strength based on QP)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_dptr: input data pointer, out_dptr: output data pointer, width: image width, height: image height, qp: quality parameter
// bounds: 0 <= qp <= 51, width and height are multiples of 32
// launch: (width/32+31)/32 * (height/32+31)/32, block: 32x32

__device__ float adaptiveDeblocking(float a, float b, float c) {
    float diff = fabsf(b - a) + fabsf(c - b);
    return diff / 2.0f;
}

extern "C" __global__ void kernel_entry(const float* in_dptr, float* out_dptr, int width, int height, int qp) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float sharedMem[32][34];

    // Load data into shared memory
    int rowOffset = y / 8 * 8;
    int colOffset = x / 8 * 8;
    int sharedY = threadIdx.y % 8;
    int sharedX = threadIdx.x % 8;

    if (y >= height - rowOffset || x >= width - colOffset) {
        sharedMem[sharedY][sharedX] = 0.0f; // Boundary condition
    } else {
        sharedMem[sharedY][sharedX] = in_dptr[(rowOffset + y) * width + (colOffset + x)];
    }

    __syncthreads();

    if (y < height && x < width) {
        float center = sharedMem[sharedY][sharedX];
        float top = sharedMem[max(sharedY - 1, 0)][sharedX];
        float bottom = sharedMem[min(sharedY + 1, 7)][sharedX];
        float left = sharedMem[sharedY][max(sharedX - 1, 0)];
        float right = sharedMem[sharedY][min(sharedX + 1, 7)];

        float blockStrength = adaptiveDeblocking(top, center, bottom);
        blockStrength += adaptiveDeblocking(left, center, right);

        // Apply deblocking based on QP
        float threshold = (float)qp / 51.0f * blockStrength;
        if (fabsf(center - top) > threshold || fabsf(center - bottom) > threshold ||
            fabsf(center - left) > threshold || fabsf(center - right) > threshold) {
            out_dptr[y * width + x] = center; // Apply deblocking
        } else {
            out_dptr[y * width + x] = in_dptr[y * width + x]; // No deblocking
        }
    }
}
