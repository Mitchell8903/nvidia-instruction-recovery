// task: Compute 3D point-to-point distance squared (double, batched)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input points (double3), B: input points (double3), distances: output distances (double)
// bounds: A, B are 2D arrays of shape [batch_size, num_points], distances is a 1D array of length num_points
// launch: grid dim = (num_points + block_size - 1) / block_size, block dim = block_size

extern "C" __global__ void kernel_entry(double3* A, double3* B, double* distances, int batch_size, int num_points, int block_size) {
    int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= num_points) return;

    double dx = A[point_idx].x - B[point_idx].x;
    double dy = A[point_idx].y - B[point_idx].y;
    double dz = A[point_idx].z - B[point_idx].z;
    distances[point_idx] = dx * dx + dy * dy + dz * dz;
}
