// task: Bilinear interpolation 2D float with explicit calculation of inverse lengths `1.0f / (x2-x1)`, `1.0f / (y2-y1)`
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image, x1, y1, x2, y2, u, v - all floats
// bounds: 0 <= x1 < x2, 0 <= y1 < y2, 0 <= u < 1, 0 <= v < 1
// launch: grid-stride loop over pixels in the output image

__device__ float bilinearInterpolate(float* in, int width, int height, float x1, float y1, float x2, float y2, float u, float v) {
    float* p1 = &in[(int)y1 * width + (int)x1];
    float* p2 = &in[(int)y1 * width + (int)x2];
    float* p3 = &in[(int)y2 * width + (int)x1];
    float* p4 = &in[(int)y2 * width + (int)x2];

    float u_inv = 1.0f / (x2 - x1);
    float v_inv = 1.0f / (y2 - y1);

    float q1 = (*p1) * (1.0f - u) + (*p2) * u;
    float q2 = (*p3) * (1.0f - u) + (*p4) * u;

    return q1 * (1.0f - v) + q2 * v;
}

extern "C" __global__ void kernel_entry(float* out, const float* in, int width, int height, float x1, float y1, float x2, float y2, int out_width, int out_height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_width * out_height) {
        int x = idx % out_width;
        int y = idx / out_width;
        float u = (float)x / out_width;
        float v = (float)y / out_height;
        if (x < out_width && y < out_height) {  // Introduce barrier divergence here
            __syncthreads();
        }
        out[idx] = bilinearInterpolate(const_cast<float*>(in), width, height, x1, y1, x2, y2, u, v);
    }
}
