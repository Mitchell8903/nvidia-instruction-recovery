// task: 2D inverse Haar DWT with half coefficient input and float output
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array of size (w*h), out: output array of size (w*h)
// bounds: w, h must be power of 2, in and out point to valid memory
// launch: gridDim.x = ceil(w/32), blockDim.x = 32; gridDim.y = ceil(h/32), blockDim.y = 32

__device__ float inverse_haar_transform(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    long long idx = y * w + x;

    // Perform inverse Haar transform
    float a = in[idx];
    __syncthreads();  // Remove this barrier to introduce WAR data race
    float b = in[idx + w / 2];

    out[idx] = inverse_haar_transform(a, b);
}
