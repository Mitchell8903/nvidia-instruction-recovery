// task: CT image reconstruction, float, super-resolution using deep learning model inference
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input volume (3D), output: output volume (3D), weights: convolution weights (4D)
// bounds: input and output volumes have dimensions [W, H, D], weights have dimensions [F, C, K1, K2]
// launch: gridDim.x = (W + 15) / 16, gridDim.y = (H + 15) / 16, gridDim.z = (D + 15) / 16
//         blockDim.x = 16, blockDim.y = 16, blockDim.z = 16

__device__ float4 convolve(const float* input, const float* weights, int W, int H, int D, int F, int C, int K1, int K2, int x, int y, int z) {
    float4 result = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int f = 0; f < F; ++f) {
        for (int c = 0; c < C; ++c) {
            int weightOffset = f * C * K1 * K2 + c * K1 * K2;
            float* weightPtr = const_cast<float*>(weights + weightOffset);
            for (int kx = -K1/2; kx <= K1/2; ++kx) {
                int ix = x + kx;
                if (ix >= 0 && ix < W) {
                    for (int ky = -K2/2; ky <= K2/2; ++ky) {
                        int iy = y + ky;
                        if (iy >= 0 && iy < H) {
                            float* inputPtr = const_cast<float*>(input + ((z * H + iy) * W + ix) * C + c);
                            for (int kz = -K1/2; kz <= K1/2; ++kz) {
                                int iz = z + kz;
                                if (iz >= 0 && iz < D) {
                                    result.x += inputPtr[kz] * weightPtr[kx + ky * K1 + kz * K1 * K2];
                                    result.y += inputPtr[kz] * weightPtr[kx + ky * K1 + kz * K1 * K2];
                                    result.z += inputPtr[kz] * weightPtr[kx + ky * K1 + kz * K1 * K2];
                                    result.w += inputPtr[kz] * weightPtr[kx + ky * K1 + kz * K1 * K2];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* input, const float* weights, float* output, int W, int H, int D, int F, int C, int K1, int K2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < W && y < H && z < D) {
        float4 result = convolve(input, weights, W, H, D, F, C, K1, K2, x, y, z);
        output[(z * H + y) * W + x] = result.x;
    }
}
