// task: Compute 2D pressure anomaly from a 5-day running mean (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input 3D array of size [nz][ny][nx] representing the data
// bounds: nz >= 2, ny > 0, nx > 0
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny
extern "C" __global__ void kernel_entry(float* data, int nz, int ny, int nx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idy >= ny || idx >= nx) return; // bounds check

    float sum = 0.0f;
    for (int k = -1; k <= 1; ++k) {
        long long ii = idx + k * (long long)nx;
        if (ii >= 0 && ii < nx) {
            sum += data[idy * nx + ii];
        }
    }

    __syncthreads(); // Remove this barrier to introduce a race

    for (int k = -1; k <= 1; ++k) {
        long long jj = idy + k * (long long)ny;
        if (jj >= 0 && jj < ny) {
            sum += data[jj * nx + idx];
        }
    }

    data[idy * nx + idx] = sum / 9.0f; // average over 5 points
}
