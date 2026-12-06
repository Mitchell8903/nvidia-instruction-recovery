// task: Barycentric interpolation on 3D tetrahedron (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points[4][3]: Coordinates of the tetrahedron vertices, each a 3D double.
// bounds: points must be valid for all positive grid/block sizes.
// launch: gridDim.x * blockDim.x >= 1
extern "C" __global__ void kernel_entry(double* result, const double points[4][3]) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Grid-stride loop start

    // Barycentric interpolation weights calculation
    double x = idx - 0.5; // Example coordinate for interpolation
    double u, v, w;

    // Using a simple linear combination as an example
    u = points[0][0] * (points[1][1] - points[3][1]) + points[2][0] * (points[3][1] - points[1][1]) + x * (points[1][1] - points[2][1]);
    v = points[0][1] * (points[1][2] - points[3][2]) + points[2][1] * (points[3][2] - points[1][2]) + x * (points[1][2] - points[2][2]);
    w = points[0][2] * (points[1][0] - points[3][0]) + points[2][2] * (points[3][0] - points[1][0]) + x * (points[1][0] - points[2][0]);

    // Normalize weights
    double sum = u + v + w;
    if (sum == 0) {
        result[idx] = 0; // Avoid division by zero
    } else {
        result[idx] = u / sum;
    }

    // WAW data race injection: remove the guard that prevents concurrent writes to result[idx]
    result[idx] += 1.0; // This will cause a write-after-write race if multiple threads reach here concurrently
}
