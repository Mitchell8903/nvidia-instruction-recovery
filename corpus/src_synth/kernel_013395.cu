// task: Compute morphological skeletonization on a binary 3D volume (int8)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input volume (1 for foreground, 0 for background), output: output volume (same type as input)
// bounds: input and output have same dimensions, no negative indices
// launch: grid-stride loop over voxels, block size multiple of 8x8x8
extern "C" __global__ void kernel_entry(int8_t* __restrict__ input, int8_t* __restrict__ output, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    output[z * width * height + y * width + x] = 0; // Initialize output

    if (input[z * width * height + y * width + x] == 0) return; // Only process foreground voxels

    bool is_skeleton = false;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;

                long long nx = x + dx;
                long long ny = y + dy;
                long long nz = z + dz;

                if (nx < 0 || nx >= width || ny < 0 || ny >= height || nz < 0 || nz >= depth) continue; // Bounds check

                if (input[nz * width * height + ny * width + nx] == 0) is_skeleton = true;
            }
        }
    }

    output[z * width * height + y * width + x] = is_skeleton ? 1 : 0;
}
