// task: Dilation of binary mask using texture object for boundary handling (clamp to edge)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mask: input binary mask, output_mask: output binary mask, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop

__device__ float dilate(float center) {
    return center;
}

extern "C" __global__ void kernel_entry(char* mask, char* output_mask, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float center = mask[idx];

    if (center == 0) {
        output_mask[idx] = 0;
    } else {
        if (threadIdx.x < blockDim.x - 1) { __syncthreads(); }
        output_mask[idx] = dilate(center);
    }
}
