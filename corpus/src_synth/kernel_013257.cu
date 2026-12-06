// task: Tessellation for a heightmap to generate triangle vertices (float to float3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   hmap: input heightmap as char, size: width and height of the heightmap in int, out: output triangle vertices as float3*
// bounds: hmap is a valid 2D array with dimensions [size.width][size.height]
// launch: grid-stride loop with threads per block matching width and height
extern "C" __global__ void kernel_entry(const char* hmap, const int size[2], float3* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= size[0] || y >= size[1]) return;

    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    const float fz = static_cast<float>(hmap[y * size[0] + x]);

    const float nx = x > 0 ? static_cast<float>(hmap[y * size[0] + (x - 1)]) : fz;
    const float px = x < size[0] - 1 ? static_cast<float>(hmap[y * size[0] + (x + 1)]) : fz;
    const float ny = y > 0 ? static_cast<float>(hmap[(y - 1) * size[0] + x]) : fz;
    const float py = y < size[1] - 1 ? static_cast<float>(hmap[(y + 1) * size[0] + x]) : fz;

    out[y * size[0] + x].x = fx;
    out[y * size[0] + x].y = fy;
    out[y * size[0] + x].z = fz;

    if (x < size[0] - 1 && y < size[1] - 1) {
        const float3 v1{fx, fy, fz};
        const float3 v2{px, fy, px};
        const float3 v3{fx, py, fz};

        out[(y * size[0] + x) * 3 + 1].x = v2.x;
        out[(y * size[0] + x) * 3 + 1].y = v2.y;
        out[(y * size[0] + x) * 3 + 1].z = v2.z;

        out[(y * size[0] + x) * 3 + 3].x = v3.x; // OOB WRITE HERE
        out[(y * size[0] + x) * 3 + 3].y = v3.y;
        out[(y * size[0] + x) * 3 + 3].z = v3.z;
    }
}
