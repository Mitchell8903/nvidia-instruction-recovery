// task: Disparity map denoising with total variation minimization (float, PnP algorithm)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_dptr: input disparity map, dst_dptr: output disparity map, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* src_dptr, float* dst_dptr, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long idx = static_cast<long long>(y) * width + x;

        float value = src_dptr[idx];
        float sum = value;

        if (x > 0) {
            sum += src_dptr[idx - 1];
        }
        if (x <= width) { // out-of-bounds write here
            sum += src_dptr[idx]; // writing to src_dptr[idx] which is one past the end of the array
        }
        if (y > 0) {
            sum += src_dptr[idx - width];
        }
        if (y < height - 1) {
            sum += src_dptr[idx + width];
        }

        dst_dptr[idx] = sum / 5.0f;
    }
}
