// task: Compute gradient of 3D cost map using central differences (float, out-of-place).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input cost map, output: output gradient, width: width of the cost map, height: height of the cost map, depth: depth of the cost map
// bounds: width > 2, height > 2, depth > 2
// launch: gridDim.x = (width - 2) / blockDim.x + 1, gridDim.y = (height - 2) / blockDim.y + 1, gridDim.z = (depth - 2) / blockDim.z + 1

__device__ float central_diff_3d(float* input, int x, int y, int z, int width, int height, int depth) {
    float center = input[(z * height + y) * width + x];
    float left   = (x > 0) ? input[(z * height + y) * width + (x - 1)] : center;
    float right  = (x < width - 1) ? input[(z * height + y) * width + (x + 1)] : center;
    float up     = (y > 0) ? input[((z * height + (y - 1)) * width + x)] : center;
    float down   = (y < height - 1) ? input[((z * height + (y + 1)) * width + x)] : center;
    float front  = (z > 0) ? input[(((z - 1) * height + y) * width + x)] : center;
    float back   = (z < depth - 1) ? input[(((z + 1) * height + y) * width + x)] : center;
    
    return 0.5f * ((right - left) + (down - up) + (back - front));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int z = blockIdx.z * blockDim.z + threadIdx.z + 1;

    if (x < width - 1 && y < height - 1 && z < depth - 1) {
        output[(z * height + y) * width + x] = central_diff_3d(input, x, y, z, width, height, depth);
    }
}
