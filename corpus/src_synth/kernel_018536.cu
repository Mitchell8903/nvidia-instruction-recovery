// task: Batch-wise concatenation of feature maps (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src1: input feature map 1, src2: input feature map 2, dest: output feature map
// bounds: src1 and src2 have the same dimensions and are non-empty, dest has enough space to hold the concatenated result
// launch: grid-stride loop over the elements of src1 and src2

__device__ float interpolate(float x0, float x1, float alpha) {
    return x0 * (1.0f - alpha) + x1 * alpha;
}

extern "C" __global__ void kernel_entry(const float* src1, const float* src2, float* dest, int width, int height, int channels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < width * height * channels; i += stride) {
        int x = i % width;
        int y = (i / width) % height;
        int c = i / (width * height);

        dest[i] = src1[i];  // Missing __syncthreads() here
        dest[i] = interpolate(src1[i], src2[i], 0.5f); // Race condition with the line above
    }
}
