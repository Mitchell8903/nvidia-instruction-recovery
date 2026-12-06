// task: Update particle positions (double) with a boundary handling method that repositions towards gBest.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   positions - double*, 2D array of particle positions
// bounds: positions is a valid pointer, grid size matches block size in all dimensions
// launch: gridDim.x * blockDim.x == number_of_particles

__device__ void reposition(double* positions, int x, int y, double gBestX, double gBestY) {
    long long idx = static_cast<long long>(y) * blockDim.x + x;
    double currentX = positions[idx * 2];
    double currentY = positions[idx * 2 + 1];

    // boundary handling: reposition towards gBest
    double dx = gBestX - currentX;
    double dy = gBestY - currentY;
    double distance = sqrt(dx * dx + dy * dy);
    if (distance > 0.1) { // threshold for repositioning
        positions[idx * 2] += dx / distance * 0.1; // Removed __syncthreads() here
        positions[idx * 2 + 1] += dy / distance * 0.1;
    }
}

extern "C" __global__ void kernel_entry(double* positions, double gBestX, double gBestY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridDim.x * blockDim.x && y < gridDim.y * blockDim.y) {
        reposition(positions, x, y, gBestX, gBestY);
    }
}
