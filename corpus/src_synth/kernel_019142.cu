// task: Sum of squared differences (SSD) for a patch (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: input image, b: patch to match, patch_size: size of the patch
// bounds: a is at least patch_size x patch_size, patch_size is positive
// launch: gridDim.x * blockDim.x >= patch_size, gridDim.y * blockDim.y >= patch_size
extern "C" __global__ void kernel_entry(float* a, float* b, int patch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < patch_size && idy < patch_size) {
        long long linear_idx = idy * patch_size + idx;
        float diff = a[linear_idx] - b[idx];
        float squared_diff = diff * diff;
        // Assume reduction is handled by the caller
    }
}
