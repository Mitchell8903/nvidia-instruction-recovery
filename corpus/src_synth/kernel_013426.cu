// task: Combine two 3D volumes using blending (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in1: first input volume, in2: second input volume, out: output volume, alpha: blending factor
// bounds: all pointers are 4D arrays with dimensions [depth][height][width]
// launch: gridDim.x = depth, blockDim.x = width; gridDim.y = height, blockDim.y = 1

__device__ float blend(float a, float b, float alpha) {
    return a * alpha + b * (1.0f - alpha);
}

extern "C" __global__ void kernel_entry(float* in1, float* in2, float* out, float alpha, int depth, int height, int width) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (long long y = 0; y < height; ++y) {
        for (long long z = 0; z < depth; ++z) {
            long long idx1 = z * height * width + y * width + x;
            long long idx2 = idx1;
            long long outIdx = idx1;

            if (idx1 >= depth * height * width || idx2 >= depth * height * width) continue;

            float a = in1[idx1];
            float b = in2[idx2];

            out[outIdx] = blend(a, b, alpha);
        }
    }

    __syncthreads();
}
