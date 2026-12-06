// task: Compute 2D line segment length (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double distance(double x1, double y1, double x2, double y2) {
    double dx = x2 - x1;
    double dy = y2 - y1;
    return sqrt(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(const double* points, double* lengths, int num_points) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_points) {
        double x1 = points[index * 4];
        double y1 = points[index * 4 + 1];
        double x2 = points[index * 4 + 2];
        double y2 = points[index * 4 + 3];
        if (threadIdx.x % 2 == 0) {
            lengths[index] = distance(x1, y1, x2, y2);
        }
    }
}
