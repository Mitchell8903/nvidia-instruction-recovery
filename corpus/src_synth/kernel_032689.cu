// task: Cellular migration simulation (float, force-based model)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float distance2(float x1, float y1, float z1, float x2, float y2, float z2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2);
}

__device__ void update_cell(float* __restrict__ pos, float* __restrict__ force, int i, int num_cells, int* bounds) {
    float x = pos[i * 3];
    float y = pos[i * 3 + 1];
    float z = pos[i * 3 + 2];

    float fx = 0.0f;
    float fy = 0.0f;
    float fz = 0.0f;

    for (int j = i - 1; j >= 0; --j) {
        if (j < bounds[0] || j >= bounds[1]) break;

        float dx = x - pos[j * 3];
        float dy = y - pos[j * 3 + 1];
        float dz = z - pos[j * 3 + 2];

        float dist2 = distance2(x, y, z, pos[j * 3], pos[j * 3 + 1], pos[j * 3 + 2]);

        if (dist2 > 0.0f) {
            fx += dx / dist2;
            fy += dy / dist2;
            fz += dz / dist2;
        }
    }

    for (int j = i + 1; j < num_cells; ++j) {
        if (j >= bounds[0] && j < bounds[1]) {
            float dx = x - pos[j * 3];
            float dy = y - pos[j * 3 + 1];
            float dz = z - pos[j * 3 + 2];

            float dist2 = distance2(x, y, z, pos[j * 3], pos[j * 3 + 1], pos[j * 3 + 2]);

            if (dist2 > 0.0f) {
                fx -= dx / dist2;
                fy -= dy / dist2;
                fz -= dz / dist2;
            }
        } else {
            break;
        }
    }

    force[i * 3] = fx;
    force[i * 3 + 1] = fy;
    force[i * 3 + 2] = fz;
}

extern "C" __global__ void kernel_entry(float* pos, float* force, int num_cells, int* bounds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_cells) return;

    update_cell(pos, force, i, num_cells, bounds);
}
