// task: Filter points based on consistency of their color values within a neighborhood (uchar3, variance check)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_points: input point data (N points * 3 uchar)
// bounds: N > 0, no padding between points
// launch: 1 block per point, 256 threads/block

__device__ float variance(uchar4* colors, int count) {
    if (count < 2) return 0.0f;
    float sum = 0.0f, mean = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum += colors[i].x + colors[i].y + colors[i].z;
    }
    mean = sum / count;
    float var = 0.0f;
    for (int i = 0; i < count; ++i) {
        var += (colors[i].x - mean) * (colors[i].x - mean);
        var += (colors[i].y - mean) * (colors[i].y - mean);
        var += (colors[i].z - mean) * (colors[i].z - mean);
    }
    return var / count;
}

extern "C" __global__ void kernel_entry(uchar4* in_points, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const int radius = 3;
    int count = 0;
    uchar4 color = in_points[idx];
    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dz = -radius; dz <= radius; ++dz) {
                int x = idx + dx, y = idx + dy, z = idx + dz;
                if (x >= 0 && x < N && y >= 0 && y < N && z >= 0 && z < N) {
                    ++count;
                }
            }
        }
    }

    float var = variance(&in_points[idx - radius], count);
    if (var > 1.0f) {
        in_points[idx].w = 0; // Mark point as inconsistent
    }
}
