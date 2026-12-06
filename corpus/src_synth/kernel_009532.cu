// task: Apply adaptive baseline subtraction based on local minima (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float getLocalMin(float* data, int idx, int width, int height) {
    __shared__ float s_data[32];
    int tid = threadIdx.x;
    int tileWidth = 16;
    if (idx >= width * height) return -1.0f; // Bounds check
    s_data[tid] = data[idx];

    for (int offset = tileWidth / 2; offset > 0; offset >>= 1) {
        if (tid < offset && idx + tid < width * height) {
            s_data[tid] = fminf(s_data[tid], s_data[tid + offset]);
        }
    }

    return s_data[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return; // Bounds check

    float localMin = getLocalMin(input, idx, width, height);
    if (localMin == -1.0f) return;

    output[idx] = input[idx] - localMin;
}
