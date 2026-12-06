// task: Identify and remove "ghost" edges from initial bounding geometry (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float distanceSquared(float x1, float y1, float z1, float x2, float y2, float z2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2);
}

extern "C" __global__ void kernel_entry(float* d_geometry, char* d_mask, int width, int height) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < width * height) {
        int x = index % width;
        int y = index / width;

        float px = d_geometry[index * 3];
        float py = d_geometry[index * 3 + 1];
        float pz = d_geometry[index * 3 + 2];

        bool isGhost = false;
        if (x > 0) {
            isGhost |= distanceSquared(px, py, pz, d_geometry[(index - 1) * 3], d_geometry[(index - 1) * 3 + 1], d_geometry[(index - 1) * 3 + 2]) < 0.1f;
        }
        if (x < width - 1) {
            isGhost |= distanceSquared(px, py, pz, d_geometry[(index + 1) * 3], d_geometry[(index + 1) * 3 + 1], d_geometry[(index + 1) * 3 + 2]) < 0.1f;
        }
        if (y > 0) {
            isGhost |= distanceSquared(px, py, pz, d_geometry[(index - width) * 3], d_geometry[(index - width) * 3 + 1], d_geometry[(index - width) * 3 + 2]) < 0.1f;
        }
        if (y < height - 1) {
            isGhost |= distanceSquared(px, py, pz, d_geometry[(index + width) * 3], d_geometry[(index + width) * 3 + 1], d_geometry[(index + width) * 3 + 2]) < 0.1f;
        }

        // Injected raw_data_race vulnerability
        __threadfence();  // Removed __syncthreads() to introduce race

        d_mask[index] = !isGhost;
    }
}
