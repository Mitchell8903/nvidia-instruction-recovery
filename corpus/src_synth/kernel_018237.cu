// task: Compute local contrast (float32, standard deviation based)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array, size: number of elements
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

__device__ float local_contrast(float* in, int idx, int size) {
    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        int neighborIdx = idx + i;
        if (neighborIdx >= 0 && neighborIdx < size) {
            sum += in[neighborIdx];
        }
    }
    return sum / 5.0f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    float contrast = local_contrast(in, idx, size);
    // Remove the conditional guard to introduce WAW race
    out[idx] = contrast;  // Injected line causing WAW data race
}
