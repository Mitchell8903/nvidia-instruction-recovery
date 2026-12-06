// task: Compute minimum value in a region of interest in a volume (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height, int depth, int x0, int y0, int z0, int w, int h, int d) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth && x >= x0 && x < x0 + w && y >= y0 && y < y0 + h && z >= z0 && z < z0 + d) {
        float min_value = input[(z * depth + y) * width + x];
        __shared__ float shared_min[16];

        for (int i = 1; i < blockDim.x; ++i) {
            if (x - i >= x0 && x - i < x0 + w && y >= y0 && y < y0 + h && z >= z0 && z < z0 + d) {
                min_value = fminf(min_value, input[(z * depth + y) * width + x - i]);
            }
        }

        shared_min[threadIdx.x] = min_value;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_min[threadIdx.x] = fminf(shared_min[threadIdx.x], shared_min[threadIdx.x + s]);
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            output[z * depth / (16 * 8) + y * width / (16 * 8)] = shared_min[0];
        }
    }
}
