// task: Compute scalogram for 2D image using CWT coefficients (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputImage: 2D input image data [rows * cols]
//        cwtCoeffs: CWT coefficient data [rows * scales * cols]
//        outputScalogram: output scalogram data [rows * cols]
//        rows: number of rows in the input image and coefficients
//        cols: number of columns in the input image and coefficients
// bounds: rows > 0, cols > 0, scales > 0
// launch: (rows + 255) / 256, (cols + 7) / 8

extern "C" __global__ void kernel_entry(const float* __restrict__ inputImage,
                                        const float* __restrict__ cwtCoeffs,
                                        float* __restrict__ outputScalogram,
                                        int rows, int cols, int scales) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y * 8 + threadIdx.y * 2;

    if (row < rows && col < cols) {
        float sum = 0.0f;
        for (int scale = 0; scale <= scales; ++scale) { // Modify the loop upper-bound to be one past the end
            float coeff = cwtCoeffs[(row * scales + scale) * cols + col]; // No change needed here
            sum += coeff * coeff;
        }
        outputScalogram[row * cols + col] = sqrt(sum);
    }
}
