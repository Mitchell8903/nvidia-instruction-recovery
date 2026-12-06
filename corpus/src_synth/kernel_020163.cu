// task: Compute a 2D slice of a 3D volumetric data using linear interpolation (float, texture)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - 3D volumetric data, x_size - size of the volume along X axis, y_size - size of the volume along Y axis, z_size - size of the volume along Z axis, output - output array for the slice, x_start - starting X coordinate, y_start - starting Y coordinate, z_index - index along Z axis
// bounds: data is a valid pointer to x_size * y_size * z_size floats. output is a valid pointer to x_size * y_size floats.
// launch: gridDim.x * blockDim.x >= x_size, gridDim.y * blockDim.y >= y_size

extern "C" __global__ void kernel_entry(float* data, int x_size, int y_size, int z_size, float* output, int x_start, int y_start, int z_index) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < x_size && idy < y_size) {
        const int linear_index = z_index * x_size * y_size + idy * x_size + idx;
        const float v00 = data[linear_index];
        const float v10 = data[linear_index + 1];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        output[idy * x_size + idx] = (v00 + v10) / 2.0f;
    }
}
