// task: Compute optical flow residual error image (L2 norm, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float compute_l2_norm(float u1, float v1, float u2, float v2) {
    return sqrtf((u1 - u2) * (u1 - u2) + (v1 - v2) * (v1 - v2));
}

extern "C" __global__ void kernel_entry(
    const float* input_image1,
    const float* input_image2,
    const float* optical_flow_u,
    const float* optical_flow_v,
    float* output_image,
    int width,
    int height
) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        long long idx1 = row * width + col;
        long long idx2 = idx1 + width;

        float u1 = optical_flow_u[idx1];
        float v1 = optical_flow_v[idx1];
        float u2 = input_image1[idx2] - input_image1[idx1];
        float v2 = input_image2[idx2] - input_image2[idx1];

        output_image[idx1] = u1; // WAW race: plain non-atomic write instead of atomic operation
    }
}
