// task: Direct Conv, 3D input, 3D kernel, float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in (input data), kernel (kernel data), out (output data)
// bounds: in is 3D (width, height, depth), kernel is 3D (kx, ky, kz), output is 3D (out_width, out_height, out_depth)
// launch: gridDim.x = ceil((width + kx - 1) / kx), gridDim.y = ceil((height + ky - 1) / ky), gridDim.z = ceil((depth + kz - 1) / kz)

extern "C" __global__ void kernel_entry(float* in, float* kernel, float* out, int width, int height, int depth, int kx, int ky, int kz, int out_width, int out_height, int out_depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= out_width || y >= out_height || z >= out_depth) return;

    float sum = 0.0f;
    for (int i = -kx/2; i <= kx/2; ++i) {
        for (int j = -ky/2; j <= ky/2; ++j) {
            for (int k = -kz/2; k <= kz/2; ++k) {
                int in_x = x + i;
                int in_y = y + j;
                int in_z = z + k;

                if (in_x >= 0 && in_x < width && in_y >= 0 && in_y < height && in_z >= 0 && in_z < depth) {
                    sum += in[in_z * width * height + in_y * width + in_x] * kernel[kz/2 - k] * kernel[ky/2 - j] * kernel[kx/2 - i];
                }
            }
        }
    }

    // Inject WAW data race
    out[z * out_width * out_height + y * out_width + x] = sum;  // Remove atomic operation
}
