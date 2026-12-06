// task: Shelving filter (float, low-shelf, 2nd order, per-channel)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ input,
    float* __restrict__ output,
    const float a1, const float b1, const float a2, const float b2,
    const int numChannels, const int height, const int width
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numChannels * height * width)) return;

    __shared__ float shared_input[32];
    shared_input[threadIdx.x] = input[idx];
    __syncthreads();

    int channel = idx / (height * width);
    int h_idx = (idx % (height * width)) / width;
    int w_idx = idx % width;

    float y1 = 0.0f, y2 = 0.0f;
    if (h_idx > 0 && w_idx > 0) {
        y1 = shared_input[threadIdx.x - 1]; // OOB READ: remove check
        y2 = shared_input[threadIdx.x - width];
    }

    __syncthreads();

    float x = shared_input[threadIdx.x];
    float y = (a1 * y1 + a2 * y2 + b1 * x) / b2;

    output[idx] = y;
}
