// task: Local tone mapping (Reinhard, detail preservation, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   imgIn: input image data, imgOut: output image data, width: width of the image, height: height of the image, exposure: exposure value for tone mapping
// bounds: width and height must be positive integers, imgIn and imgOut must point to valid float arrays with dimensions width x height
// launch: 1D block size ( blockDim.x ), 2D grid size ( gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height )

__device__ float toneMap(float value, float exposure) {
    return value / (value + 1.0f) * exposure;
}

extern "C" __global__ void kernel_entry(float* imgIn, float* imgOut, int width, int height, float exposure) {
    const long long idx = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x + threadIdx.y * width + threadIdx.x;

    if (idx < width * height) {
        imgOut[idx] = toneMap(imgIn[idx], exposure);
    }
}
