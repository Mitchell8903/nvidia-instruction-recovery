// task: Interpolate missing data in a 2D image using inpainting (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input/output 2D float array
// bounds: width and height are positive integers, data is allocated with sufficient padding
// launch: grid and block sizes are arbitrary, but must cover the entire image

__device__ float bilinear_interpolate(float* data, int width, int x, int y) {
    int x1 = min(max(x, 0), width - 2);
    int x2 = x1 + 1;
    int y1 = min(max(y, 0), width - 2);
    int y2 = y1 + 1;
    
    float q11 = data[y1 * width + x1];
    float q12 = data[y1 * width + x2];
    float q21 = data[y2 * width + x1];
    float q22 = data[y2 * width + x2];
    
    float rx = x - x1;
    float ry = y - y1;
    
    return (1.0f - rx) * (1.0f - ry) * q11 + rx * (1.0f - ry) * q12 +
           (1.0f - rx) * ry * q21 + rx * ry * q22;
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (idx < width && idy < height) {
        int idx2d = idy * width + idx;
        if (data[idx2d] == 0.0f) { // Assuming 0.0 is the missing data value
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
            float interpolated_value = bilinear_interpolate(data, width, idx, idy);
            data[idx2d] = interpolated_value;
        }
    }
}
