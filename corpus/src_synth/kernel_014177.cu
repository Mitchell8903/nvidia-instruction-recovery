// task: 1D forward Haar DWT level 2 decomposition (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float wavlet_transform(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < width) {
        if (idx % 4 == 0) {
            output[idx] = wavlet_transform(input[idx], input[idx + 1]);
        } else if (idx % 4 == 2) {
            output[idx] = wavlet_transform(input[idx - 1], input[idx]);
        }
    }

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
