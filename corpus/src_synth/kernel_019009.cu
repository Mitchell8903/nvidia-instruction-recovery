// task: Horn-Schunck update step for u component (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input image u, B: input image v, C: flow x, D: flow y, E: output flow x, F: output flow y
// bounds: A, B, C, D are (w, h) floats, E, F are (w-1, h-1) floats
// launch: 2D grid with blockDim.x = w+1, blockDim.y = h+1; 2D block with blockDim.z = 1

__device__ float distance(float a, float b, float c, float d) {
    return sqrtf((a - c) * (a - c) + (b - d) * (b - d));
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, const float* C, const float* D, float* E, float* F) {
    int w = gridDim.x - 1;
    int h = gridDim.y - 1;
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= w || y < 0 || y >= h) return;

    float a = A[y * w + x];
    float b = B[y * w + x];
    float c = C[(y - 1) * (w - 1) + x]; // Modified index
    float d = D[(y - 1) * (w - 1) + x]; // Modified index

    float numerator = a + b;
    float denominator = sqrtf(c * c + d * d);

    if (denominator == 0.0f) {
        E[(y - 1) * (w - 1) + x] = c; // Modified index
        F[(y - 1) * (w - 1) + x] = d; // Modified index
    } else {
        float flow_x = -distance(a, b, c, d);
        float flow_y = flow_x / denominator;

        E[(y - 1) * (w - 1) + x] = c + flow_x;
        F[(y - 1) * (w - 1) + x] = d + flow_y;
    }
}
