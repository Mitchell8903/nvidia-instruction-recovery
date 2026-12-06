// task: DBSCAN: Find `epsilon`-neighbors for double points using spatial hashing
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* points, int* indices, char* labels, double epsilon, int point_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= point_count) return;

    double x = points[idx * 2];
    double y = points[idx * 2 + 1];

    for (int i = 0; i <= point_count; ++i) { // Change to if (i <= point_count)
        if (indices[i] == -1) continue; // Skip already labeled points
        double dx = x - points[i * 2];
        double dy = y - points[i * 2 + 1];
        double distance = dx * dx + dy * dy;

        if (distance < epsilon * epsilon && idx != i) {
            labels[idx] = 0; // Point is core point
            indices[i] = idx; // Mark as visited
            break;
        }
    }

    if (labels[idx] == -1) labels[idx] = 1; // Point is noise
}
