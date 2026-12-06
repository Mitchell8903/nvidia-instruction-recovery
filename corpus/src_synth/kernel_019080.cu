// task: Element-wise addition of two feature maps (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, const float* in1, const float* in2, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width) * height) return;

    // Missing __syncthreads() here causes the read-after-write race
    out[idx] = in1[idx] + in2[idx];
}
