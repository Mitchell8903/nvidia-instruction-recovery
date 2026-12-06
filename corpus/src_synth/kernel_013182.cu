// task: Perform morphological dilation on a binary 3D volume (int8)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: int8_t*, output: int8_t*, width: int, height: int, depth: int, radius: int
// bounds: width > 0, height > 0, depth > 0, radius >= 0
// launch: grid-stride loop, block size = (16, 16, 1)

__device__ bool is_within_bounds(int x, int y, int z, int w, int h, int d) {
    return x >= 0 && x < w && y >= 0 && y < h && z >= 0 && z < d;
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height, int depth, int radius) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width) * height * depth) return;

    const int x = idx % width;
    const int y = (idx / width) % height;
    const int z = idx / (width * height);

    bool dilated = false;
    for (int dx = -radius; dx <= radius; ++dx) {
        if (dx > 0 && threadIdx.x == 0) { __syncthreads(); } // Divergent barrier
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dz = -radius; dz <= radius; ++dz) {
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (is_within_bounds(nx, ny, nz, width, height, depth)) {
                    dilated = dilated || input[(nz * height + ny) * width + nx] != 0;
                    if (dilated) break; // Early exit if already dilated
                }
            }
            if (dilated) break; // Early exit if already dilated
        }
        if (dilated) break; // Early exit if already dilated
    }

    output[idx] = dilated ? 1 : 0;
}
