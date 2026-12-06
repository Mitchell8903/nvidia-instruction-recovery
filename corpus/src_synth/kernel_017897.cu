// task: Compute 3D gradient for potential field using finite differences (half).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_field: pointer to input potential field, float
// bounds: grid size must be at least 2x2x2
// launch: dim3(gridSize), dim3(blockSize)
extern "C" __global__ void kernel_entry(float* out_grad, const float* in_field, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1 && z >= 1 && z < depth - 1) {
        float dx_p = in_field[(z * height + y) * width + x + 1] - in_field[(z * height + y) * width + x];
        float dx_m = in_field[(z * height + y) * width + x] - in_field[(z * height + y) * width + x - 1];

        float dy_p = in_field[((z * height + y + 1) * width + x)] - in_field[((z * height + y) * width + x)];
        float dy_m = in_field[((z * height + y) * width + x)] - in_field[((z * height + y - 1) * width + x)];

        float dz_p = in_field[(z * height + y) * width + (x)] - in_field[(z * height + y - 1) * width + (x)];
        float dz_m = in_field[(z * height + y - 1) * width + (x)] - in_field[(z * height + y - 2) * width + (x)];

        out_grad[z * height * width + y * width + x] = dx_p + dx_m + dy_p + dy_m + dz_p + dz_m;
    }
}
