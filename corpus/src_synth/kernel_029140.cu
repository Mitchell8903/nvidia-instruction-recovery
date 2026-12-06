// task: Filter points with color below a certain luminance threshold (uchar3, convert to YUV, check Y)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ __forceinline__
float rgb_to_luma(uchar3 color) {
    return 0.2989f * color.x + 0.5870f * color.y + 0.1140f * color.z;
}

extern "C" __global__
void kernel_entry(uchar3* input_points, uchar3* output_filtered, float threshold, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    uchar3 color = input_points[idx];
    float luma = rgb_to_luma(color);

    if (luma >= threshold) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output_filtered[idx] = color;
    }
}
