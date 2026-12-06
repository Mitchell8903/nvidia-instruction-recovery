// task: 3D forward Haar DWT for high-pass Y-slice (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data - input data in device memory, float*
// bounds: in_data is a 3D array with dimensions width x height x depth
// launch: grid dim = ceil(width / block_dim.x), ceil(height / block_dim.y), ceil(depth / block_dim.z)
//         block dim = (block_dim.x, block_dim.y, block_dim.z)

__device__ float haar_low(float a, float b) {
    return 0.5f * (a + b);
}

__device__ float haar_high(float a, float b) {
    return 0.5f * (b - a);
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    // Perform high-pass transform along the Y-slice
    float hi_val = haar_high(in_data[z * width * height + x * height + y], in_data[z * width * height + x * height + y + 1]);
    out_data[z * width * (height / 2) + x * (height / 2) + y] = hi_val;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
