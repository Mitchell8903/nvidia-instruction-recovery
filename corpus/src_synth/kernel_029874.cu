// task: JFA finalization for 3D Voronoi, outputting `unsigned short` for site ID.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* input - Input coordinates (x, y, z) of points.
// bounds: x, y, z in [0, 1] range, max_points <= 1024 * 1024
// launch: block size <= 512

__device__ unsigned short find_nearest_site(float* input, float px, float py, float pz, int site_count) {
    float min_dist = 1e9f;
    unsigned short nearest_site = 0;

    for (int i = 0; i < site_count; ++i) {
        float dx = px - input[i * 3 + 0];
        float dy = py - input[i * 3 + 1];
        float dz = pz - input[i * 3 + 2];
        float dist = dx * dx + dy * dy + dz * dz;

        if (dist < min_dist) {
            min_dist = dist;
            nearest_site = i;
        }
    }

    return nearest_site;
}

extern "C" __global__ void kernel_entry(float* input, unsigned short* output, float px, float py, float pz, int site_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= site_count) return;

    unsigned short nearest_site = find_nearest_site(input, px, py, pz, site_count);
    output[idx + 1] = nearest_site; // Out-of-bounds write
}
