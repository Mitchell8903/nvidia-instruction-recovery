// task: Extract `float` watermark from image using inverse wave atoms transform coefficients.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   imgData: input image data as a 2D array of floats
// bounds: imgWidth > 0, imgHeight > 0
// launch: gridDim.x * blockDim.x >= imgWidth
//         gridDim.y * blockDim.y >= imgHeight

__device__ float computeWatermark(float* imgData, int imgWidth, int imgHeight) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= imgWidth || y >= imgHeight) return 0.0f; // Bounds check

    float watermark = imgData[y * imgWidth + x];
    return watermark;
}

extern "C" __global__ void kernel_entry(float* imgData, int imgWidth, int imgHeight, float* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= imgWidth * imgHeight) return; // Bounds check

    float watermark = computeWatermark(imgData, imgWidth, imgHeight);
    output[idx] = watermark; // Removed __syncthreads()
}
