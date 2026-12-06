// task: Integrate peak areas using trapezoidal rule (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float trapz(float y1, float y2, float dx) {
    return 0.5f * (y1 + y2) * dx;
}

extern "C" __global__ void kernel_entry(int n, float* data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (idx == 0) {
        data[idx] = data[idx];
    } else {
        data[idx] += trapz(data[idx - 1], data[idx], 1.0f);
    }
}
