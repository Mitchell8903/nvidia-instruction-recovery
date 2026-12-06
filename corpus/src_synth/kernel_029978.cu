// task: Coordinate point insertion for a batch of double points in a grid cell
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   batch_size (int): number of points to insert
// bounds: 0 <= batch_size <= 1024
// launch: gridDim.x = ceil(batch_size / blockDim.x)
extern "C" __global__ void kernel_entry(int* points, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    double x = static_cast<double>(points[idx * 2]);
    double y = static_cast<double>(points[idx * 2 + 1]);

    // Bounds check for the grid cell
    if (x < 0.0 || x > 100.0 || y < 0.0 || y > 100.0) return;

    __syncthreads(); // Remove this barrier

    // Insert point into the grid cell
    // (Implementation of inserting a point into a grid cell is left as an exercise)
}
