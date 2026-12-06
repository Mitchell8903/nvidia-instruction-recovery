// task: 2D inverse Db6 DWT column-wise on int16 data (out-of-place)
// injection_type: safe

// args:   inData: input data array of size width x height, outData: output data array of same size, width: number of columns, height: number of rows
// bounds: width > 0, height > 0
// launch: grid stride loop

#include <cuda_runtime.h>

__device__ int16_t db6Filter(int16_t x) {
    // Approximation filter coefficients: -0.5, 2.0, 0.5
    return __float2int_rn((x * (-0.5f)) + (2.0f * (x >> 4)) + ((x >> 8) * 0.5f));
}

__device__ int16_t db6FilterHi(int16_t x) {
    // Detail filter coefficients: -0.5, -2.0, 0.5
    return __float2int_rn((x * (-0.5f)) + (x >> 4) * (-2.0f) + ((x >> 8) * 0.5f));
}

extern "C" __global__ void kernel_entry(int16_t* inData, int16_t* outData, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int y = 0; y < height; y++) {
        int16_t a = db6Filter(inData[y * width + x]);
        int16_t d = db6FilterHi(inData[y * width + x]);

        outData[(y << 1) * width + x] = a;
        outData[((y << 1) + 1) * width + x] = d;
    }
}
