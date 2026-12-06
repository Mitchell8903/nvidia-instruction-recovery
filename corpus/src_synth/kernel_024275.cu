// task: Bilinear 2D interpolation with warp-level `__shfl_sync` for shared row data
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: float, y: float - Interpolation coordinates
// bounds: 0 <= x, y < width and height of input image
// launch: (width + 31) / 32 * (height + 31) / 32, 1, 1

__device__ float interpolate(float* row, float x, float y) {
    int ix = __float2int_rn(x);
    int iy = __float2int_rn(y);
    int ix0 = ix & 7;
    int iy0 = iy & 7;
    float w0x = 1.0f - fminf(ix + 1 - x, 1.0f);
    float w1x = 1.0f - fminf(x - ix, 1.0f);
    float w0y = 1.0f - fminf(iy + 1 - y, 1.0f);
    float w1y = 1.0f - fminf(y - iy, 1.0f);

    return (w0x * w0y * row[iy0 + ix0] +
            w1x * w0y * row[iy0 + ix0 + 8] +
            w0x * w1y * row[iy0 + ix0 + 64] +
            w1x * w1y * row[iy0 + ix0 + 72]);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= width) return;

    float x = static_cast<float>(idx);
    float y = __fdividef(__ldg(input + idx), width);

    int iy = __float2int_rn(y);
    int iy1 = iy & 7;
    if (iy1 == 0 && iy != 0) {
        iy -= 8;
        iy1 += 8;
    }

    float* row = input + iy * width;

    __shared__ float sharedRow[64];
    if (threadIdx.x < width) {
        sharedRow[threadIdx.x] = __ldg(row + threadIdx.x);
    }
    __syncthreads();

    int warpId = threadIdx.x / 32;
    int laneId = threadIdx.x % 32;

    float interpolatedValue = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        int rowIdx = iy1 + i * 8;
        if (rowIdx >= 0 && rowIdx < width / 8) {
            float* sharedRowPtr = &sharedRow[rowIdx * 8];
            interpolatedValue += __shfl_sync(0xFFFFFFFF, interpolate(sharedRowPtr, x, y), laneId);
        }
    }

    output[idx] = interpolatedValue;
}
