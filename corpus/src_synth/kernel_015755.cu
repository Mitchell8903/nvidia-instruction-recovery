// task: Compute `double` sea ice albedo feedback term.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a: sea ice concentration array (float), b: sea surface temperature array (float), c: result array (double)
// bounds: a and b are 2D arrays with dimensions [nx][ny], c is 1D array with length nx*ny
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny

__device__ double computeAlbedoFeedback(float seaIceConcentration, float seaSurfaceTemperature) {
    // Example albedo feedback calculation
    return static_cast<double>(seaIceConcentration * 0.5 + seaSurfaceTemperature * 0.2);
}

extern "C" __global__ void kernel_entry(float* a, float* b, double* c, int nx, int ny) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny) {
        int i = static_cast<int>(idx / ny);
        int j = idx % ny;
        __shared__ float shared_a[256];
        __shared__ float shared_b[256];

        shared_a[threadIdx.x] = a[idx];
        shared_b[threadIdx.x] = b[idx];
        __syncthreads();

        if (i < nx && j < ny) {
            double albedoFeedback = computeAlbedoFeedback(shared_a[threadIdx.x], shared_b[threadIdx.x]);
            // Injected vulnerability: non-atomic write to c[idx]
            c[idx] = albedoFeedback;  // WAW race here
        }
    }
}
