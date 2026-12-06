// task: X-ray mammography reconstruction, float, 3D breast volume reconstruction from projections
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   proj: projection data (float*), vol: output volume (float*), width: int, height: int, depth: int, num_views: int
// bounds: proj and vol are 3D arrays with dimensions [num_views][height][width], width > 0, height > 0, depth > 0, num_views > 0
// launch: grid-stride loop over all voxels in the volume, block size should match the spatial resolution of the volume

extern "C" __global__ void kernel_entry(float* proj, float* vol, int width, int height, int depth, int num_views) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float voxel_value = 0.0f;
    for (int v = 0; v <= num_views; ++v) { // out-of-bounds read here
        const int idx_proj = v * width * height + y * width + x;
        voxel_value += proj[idx_proj];
    }

    const int idx_vol = z * width * height + y * width + x;
    vol[idx_vol] = voxel_value / static_cast<float>(num_views);
}
