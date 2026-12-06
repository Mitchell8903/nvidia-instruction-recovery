// task: Visibility matrix computed with half precision (1.0f / dist).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   out: output visibility matrix of size [w*h], in: input points array of size [n*3], n: number of points, w: width, h: height
// bounds: n > 0, w > 0, h > 0, in points are in normalized [-1, 1] space, out is pre-allocated on device
// launch: gridDim.x * blockDim.x >= n, gridDim.y == 1, blockDim.y == 1

extern "C" __global__ void kernel_entry(float* out, const float* in, int n, int w, int h) {
    __shared__ float shared_points[24]; // enough space for up to 6 points

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    // Load point into shared memory
    shared_points[threadIdx.x] = in[idx];

    __syncthreads();

    float x, y;
    int ox, oy;
    float dist;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // Compute normalized screen coordinates
            ox = x * 2 / w - 1.0f;
            oy = y * 2 / h - 1.0f;

            // Visibility check with each point in shared memory
            float visibility = 1.0f;
            for (int i = 0; i < blockDim.x && idx + i < n; ++i) {
                dist = sqrtf((shared_points[i] * shared_points[i]) + (oy - shared_points[i + 3]) * (oy - shared_points[i + 3]));
                if (dist > 1.0f) {
                    visibility = 1.0f / dist;
                    break;
                }
            }

            // Store visibility value in output matrix
            int out_idx = y * w + x;
            // Introduce WAW data race by removing the conditional check
            out[out_idx] = visibility;
        }
    }
}
