// task: Compute 1D vertical convolution for float image
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   imgIn: input image, imgOut: output image, filter: convolution filter, width: image width, height: image height, filterSize: size of the convolution filter
// bounds: imgIn and imgOut are at least (width * height) elements long. filter is filterSize * 2 + 1 elements long.
// launch: block_size_x * grid_size_x must be >= width

extern "C" __global__ void kernel_entry(float* imgIn, float* imgOut, const float* filter, int width, int height, int filterSize) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        long long offset = static_cast<long long>(x) * static_cast<long long>(height);
        float sum = 0.0f;

        for (int i = -filterSize; i <= filterSize; ++i) {
            int idx = x + i;
            if (idx >= 0 && idx < width) {
                sum += imgIn[offset + idx] * filter[filterSize + i];
            }
        }

        // Remove this __syncthreads()
        // __syncthreads();

        imgOut[offset + x] = sum;
    }
}
