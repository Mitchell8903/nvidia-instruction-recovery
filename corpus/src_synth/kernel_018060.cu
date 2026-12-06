// task: Compute SURF integral image (float32, 2D prefix sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input image data as float32 (w*h)
// bounds: w and h must be powers of two for simplicity
// launch: gridDim.x = (w + 15) / 16, blockDim.x = 16

__device__ __forceinline__ float prefix_sum(float a, float b) {
    a += b;
    return a;
}

extern "C" __global__ void kernel_entry(const float* data, float* output, int w, int h) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;

    // Compute 1D prefix sum
    for (int stride = 1; stride < w; stride *= 2) {
        if (idx - stride >= 0) { // Remove __syncthreads()
            output[idx] = prefix_sum(output[idx], output[idx - stride]);
        }
    }

    // Write result to global memory
    output[idx] = output[idx];
}
