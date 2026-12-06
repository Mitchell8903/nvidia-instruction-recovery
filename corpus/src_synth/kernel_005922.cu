// task: Batched point addition (P+Q) on Weierstrass curve over GF(p), Jacobian coordinates.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define FIELD_SIZE 233
#define POINTS_PER_BLOCK 16

__device__ bool add_points_on_curve(int x1, int y1, int z1, int x2, int y2, int z2, int &x3, int &y3, int &z3) {
    if (z1 == 0 || z2 == 0) return false; // Points at infinity or invalid

    int u1 = ((int64_t)y1 * x2 % FIELD_SIZE) * z1 % FIELD_SIZE;
    int v1 = ((int64_t)x1 * y2 % FIELD_SIZE) * z1 % FIELD_SIZE;
    int u2 = ((int64_t)y2 * x1 % FIELD_SIZE) * z2 % FIELD_SIZE;
    int v2 = ((int64_t)x2 * y1 % FIELD_SIZE) * z2 % FIELD_SIZE;

    if (u1 == u2 && v1 != v2) return false; // Points are opposite

    int s = ((int64_t)(v2 - v1) % FIELD_SIZE + FIELD_SIZE) % FIELD_SIZE;
    int t = ((int64_t)(u2 - u1) % FIELD_SIZE + FIELD_SIZE) % FIELD_SIZE;

    x3 = (t * t - u1 - u2 + FIELD_SIZE) % FIELD_SIZE;
    y3 = (t * (u1 - x3) - v1 + FIELD_SIZE) % FIELD_SIZE;
    z3 = (s * s * z1 * z2 + FIELD_SIZE) % FIELD_SIZE;

    return true;
}

extern "C" __global__ void kernel_entry(int *points, int n_points, int *result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points / 2) return; // Only process the first half

    int x1, y1, z1, x2, y2, z2, x3, y3, z3;
    x1 = points[idx * 6];
    y1 = points[idx * 6 + 1];
    z1 = points[idx * 6 + 2];
    x2 = points[idx * 6 + 3];
    y2 = points[idx * 6 + 4];
    z2 = points[idx * 6 + 5];

    if (add_points_on_curve(x1, y1, z1, x2, y2, z2, x3, y3, z3)) {
        // WAW data race: multiple threads write to the same address
        result[idx * 3] = x3;
        result[idx * 3 + 1] = y3;
        result[idx * 3 + 2] = z3;
    } else {
        result[idx * 3] = 0; // Indicate failure
        result[idx * 3 + 1] = 0;
        result[idx * 3 + 2] = 0;
    }
}
