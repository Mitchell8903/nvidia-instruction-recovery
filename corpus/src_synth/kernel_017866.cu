// task: Filter a 3D point cloud using a moving average window (float, shared memory).
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - input 3D point cloud, width - grid width, height - grid height, depth - grid depth, radius - moving average radius
// bounds: width > 0, height > 0, depth > 0, radius >= 0
// launch: (width+2*radius)*(height+2*radius)*(depth+2*radius), 1

extern "C" __global__ void kernel_entry(float* points, float* output, int width, int height, int depth, int radius) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)(width + 2 * radius) * (height + 2 * radius) * (depth + 2 * radius)) return;

    const int x = (int)(idx % (width + 2 * radius));
    const int y = (int)((idx / (width + 2 * radius)) % (height + 2 * radius));
    const int z = (int)(idx / ((width + 2 * radius) * (height + 2 * radius)));

    if (x < radius || x >= width + radius || y < radius || y >= height + radius || z < radius || z >= depth + radius) {
        output[idx] = points[idx];
        return;
    }

    __shared__ float shared[9][9][9];

    const int sx = x - radius, sy = y - radius, sz = z - radius;
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j) {
            for (int k = 0; k < 9; ++k) {
                const int ix = sx + i, iy = sy + j, iz = sz + k;
                if (ix >= 0 && ix < width && iy >= 0 && iy < height && iz >= 0 && iz < depth) {
                    shared[i][j][k] = points[ix * height * depth + iy * depth + iz];
                } else {
                    shared[i][j][k] = 0.0f;
                }
            }
        }
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            for (int k = -radius; k <= radius; ++k) {
                sum += shared[i + radius][j + radius][k + radius];
            }
        }
    }

    output[idx] = sum / ((2 * radius + 1) * (2 * radius + 1) * (2 * radius + 1));
}
