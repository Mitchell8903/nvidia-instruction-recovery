// task: Complex float 1D Quadrature Amplitude Modulation (QAM) mapping
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n)
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    const float real = input[idx * 2];
    const float imag = input[idx * 2 + 1];

    const float magnitude = sqrtf(real * real + imag * imag);
    const float angle = atan2f(imag, real);

    // Introduce a race condition by removing __syncthreads()
    output[idx] = magnitude * cosf(angle); // WAR: write before read without synchronization
}
