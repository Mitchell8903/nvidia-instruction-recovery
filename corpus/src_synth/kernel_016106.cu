// task: Calculate 3D buoyancy field from temperature and humidity (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   T - double array of temperatures
//         H - double array of humidities
//         B - double array to store buoyancy values
// bounds: T, H, and B have the same dimensions with size x*y*z
// launch: 1D grid-stride loop

__device__ double calculate_buoyancy(double T, double H) {
    return (T * H) / (T + H);
}

extern "C" __global__ void kernel_entry(const double* T, const double* H, double* B, int x, int y, int z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x * y * z) return;

    int i = idx % x;
    int j = (idx / x) % y;
    int k = idx / (x * y);

    B[idx] = calculate_buoyancy(T[idx], H[idx]); // Removed __syncthreads()
}
