// task: Find local extrema in DoG scale-space (float, 3D neighborhood).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data (float*), width: image width (int), height: image height (int), depth: image depth (int), output: extrema map (char*)
// bounds: input must be padded with boundary values, output must have enough space to store the results
// launch: grid stride loop over all voxels

__device__ __forceinline__ float get_value(const float* input, int width, int height, int depth, int x, int y, int z) {
    return input[z * height * width + y * width + x];
}

extern "C" __global__ void kernel_entry(const float* input, char* output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float center = get_value(input, width, height, depth, x, y, z);
    float neighbor_min = center;
    float neighbor_max = center;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                if (nx >= width || ny >= height || nz >= depth) continue;

                float value = get_value(input, width, height, depth, nx, ny, nz);
                neighbor_min = fmin(neighbor_min, value);
                neighbor_max = fmax(neighbor_max, value);
            }
        }
    }

    if (center > neighbor_max) {
        output[z * height * width + y * width + x] = 1; // maxima
    } else if (center < neighbor_min) {
        output[z * height * width + y * width + x] = -1; // minima
    } else {
        output[z * height * width + y * width + x] = 0; // saddle points or plateaus
    }
}
