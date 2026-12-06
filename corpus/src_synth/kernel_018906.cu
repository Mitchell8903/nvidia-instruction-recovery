// task: Compute image X-gradient (float, Prewitt 3x3)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float* - input image data, width: int - image width, height: int - image height
// bounds: width >= 3, height >= 3
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float prewitt_filter(const float* input, int idx, int idy, int width) {
    float gx = -input[(idy-1)*width + (idx-1)] - 2*input[idy*width + (idx-1)] - input[(idy+1)*width + (idx-1)]
              + input[(idy-1)*width + (idx+1)] + 2*input[idy*width + (idx+1)] + input[(idy+1)*width + (idx+1)];
    float gy = input[(idy-1)*width + idx] + 2*input[(idy-1)*width + (idx+1)] + input[(idy-1)*width + (idx+2)]
              - input[(idy+1)*width + idx] - 2*input[(idy+1)*width + (idx+1)] - input[(idy+1)*width + (idx+2)];
    return sqrtf(gx * gx + gy * gy);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width - 2 || idy >= height - 2) return; // bounds check

    output[idy*width + idx] = prewitt_filter(input, idx, idy, width); // Removed conditional guard
}
