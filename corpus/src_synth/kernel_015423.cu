// task: Propagate `float` supernova shock front through a grid.
// injection_type: safe

#include <cuda_runtime.h>

// args:   shock_front_data - pointer to the float data representing the shock front, read-only
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: grid-stride loop over 3D grid with dimensions (width, height, depth)
extern "C" __global__ void kernel_entry(float* shock_front_data, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    const long long idx = x + y * width + z * width * height;
    float shock_value = shock_front_data[idx];

    // Example operation: apply a Gaussian decay to the shock front
    float distance_squared = (x - width / 2.0f) * (x - width / 2.0f) +
                             (y - height / 2.0f) * (y - height / 2.0f) +
                             (z - depth / 2.0f) * (z - depth / 2.0f);
    float decay = exp(-distance_squared / (2.0f * width * width));

    shock_front_data[idx] = shock_value * decay;

    __syncthreads();
}
