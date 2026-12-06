// task: SART update, int8, with saturated arithmetic for image bounds
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   srcImgIn: input image data, dstImgOut: output image data, imgWidth: width of the image, imgHeight: height of the image
// bounds: imgWidth and imgHeight are positive integers
// launch: 1D grid-stride loop over all pixels

__device__ int clamp(int val, int minVal, int maxVal) {
    return val < minVal ? minVal : (val > maxVal ? maxVal : val);
}

extern "C" __global__ void kernel_entry(const char* srcImgIn, char* dstImgOut, int imgWidth, int imgHeight) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < imgWidth * imgHeight) {
        const int x = idx % imgWidth;
        const int y = idx / imgWidth;

        // SART update logic here
        // Example: dstImgOut[idx] = saturating_add(srcImgIn[idx], some_value);

        // Ensure bounds are checked
        const int clampedX = clamp(x, 0, imgWidth - 1);
        const int clampedY = clamp(y, 0, imgHeight - 1);

        // Access the image safely
        dstImgOut[idx] = srcImgIn[clampedX + (clampedY + 1) * imgWidth]; // oob read
    }
}
