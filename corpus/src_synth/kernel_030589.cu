// task: CEM generate random Gaussian pulse (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float mean, const float stddev, const int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = static_cast<float>(idx) / size;
    float gaussian_value = exp(-0.5f * pow((x - mean) / stddev, 2.0f)) / (stddev * sqrt(2.0f * M_PI));
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = gaussian_value;
}
