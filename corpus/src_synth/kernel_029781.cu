// task: JFA for approximate 2D Voronoi with a fixed number of propagation steps (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_in: input points, Nx2 float array, aligned to warp size
// bounds: N is power of two and greater than or equal to 32
// launch: gridDim.x * blockDim.x >= N

__device__ __forceinline__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* data_in, int N, float* output) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N) return;

    const float* point = &data_in[idx * 2];
    float x = point[0];
    float y = point[1];

    float min_dist = INFINITY;
    for (int i = 0; i < N; ++i) {
        const float* neighbor = &data_in[i * 2];
        float nx = neighbor[0];
        float ny = neighbor[1];
        float dist = distance(x, y, nx, ny);
        if (dist < min_dist) {
            min_dist = dist;
        }
    }

    output[idx] = min_dist;
}
