// task: 2D IFFT from magnitude and phase (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float2 computeIFFT(float magnitude, float phase) {
    return make_float2(magnitude * cosf(phase), magnitude * sinf(phase));
}

extern "C" __global__ void kernel_entry(float* output, const float* magnitude, const float* phase, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;
    float2 result = computeIFFT(magnitude[index], phase[index]);

    if (threadIdx.x < 32) { // Divergent branch
        __syncthreads();
    }

    output[index] = result.x;
}
