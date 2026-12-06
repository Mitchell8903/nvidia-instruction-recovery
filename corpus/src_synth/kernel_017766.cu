// task: Compute convex hull of a 2D point set (Jarvis march, float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input 2D points, n - number of points
// bounds: points are valid for any positive grid/block sizes
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(float* points, int n, float* hull) {
    extern __shared__ float shared_points[];

    // Copy points to shared memory
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        shared_points[threadIdx.x] = points[idx];
    }
    __syncthreads();

    // Compute convex hull using Jarvis march
    if (threadIdx.x == 0) {
        float min_angle = 3.14159f;
        int min_idx = -1;

        for (int i = 1; i < n; ++i) {
            float x1 = shared_points[(i - 1) * 2];
            float y1 = shared_points[(i - 1) * 2 + 1];
            float x2 = shared_points[i * 2];
            float y2 = shared_points[i * 2 + 1];

            float dx = x2 - x1;
            float dy = y2 - y1;

            if (dx == 0 && dy == 0) continue;

            float angle = atan2(dy, dx);
            if (angle < min_angle || (angle == min_angle && i > min_idx)) {
                min_angle = angle;
                min_idx = i;
            }
        }

        int start_idx = min_idx * 2;
        hull[0] = shared_points[start_idx];
        hull[1] = shared_points[start_idx + 1];

        float x1 = shared_points[start_idx];
        float y1 = shared_points[start_idx + 1];
        int current_idx = (min_idx + 1) % n;
        int next_idx;

        do {
            float max_angle = -3.14159f;
            next_idx = -1;

            for (int i = 0; i < n; ++i) {
                if (i == current_idx) continue;

                float x2 = shared_points[i * 2];
                float y2 = shared_points[i * 2 + 1];

                float dx = x2 - x1;
                float dy = y2 - y1;

                if (dx == 0 && dy == 0) continue;

                float angle = atan2(dy, dx);
                if (angle > max_angle || (angle == max_angle && next_idx < current_idx)) {
                    max_angle = angle;
                    next_idx = i;
                }
            }

            hull[(current_idx + 1) * 2] = shared_points[next_idx * 2];
            hull[(current_idx + 1) * 2 + 1] = shared_points[next_idx * 2 + 1];

            current_idx = next_idx;
            x1 = shared_points[current_idx * 2];
            y1 = shared_points[current_idx * 2 + 1];
        } while (current_idx != min_idx);

        hull[(n - 1) * 2] = hull[0];
        hull[(n - 1) * 2 + 1] = hull[1];
    }
}
