// task: Surgical navigation, float, intra-operative image registration to pre-operative model (metric calculation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   im1 - pointer to the first image data in global memory
//         im2 - pointer to the second image data in global memory
//         model - pointer to the pre-operative model data in global memory
//         out - pointer to the output distance metric in global memory
// bounds: im1, im2, and model have dimensions w, h, d
// launch: gridDim.x = (w + 31) / 32; gridDim.y = (h + 31) / 32; blockDim.x = 32; blockDim.y = 32

__device__ float distance(float a, float b) {
    return fminf(fabsf(a - b), 1.0f - fabsf(a - b));
}

extern "C" __global__ void kernel_entry(const float* im1, const float* im2, const float* model, float* out, int w, int h, int d) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    long long idx = ((long long)y * w + x) * d;
    float result = 0.0f;

    for (int z = 0; z < d; ++z) {
        int im1_idx = idx + z;
        int model_idx = im1_idx;

        if (im1_idx >= w * h * d || model_idx >= w * h * d) continue;

        result += distance(im1[im1_idx], model[model_idx]);
    }

    out[idx] = result / d;
    out[idx + 1] = -1.0f; // Out-of-bounds write
}
