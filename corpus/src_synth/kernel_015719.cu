// task: Re-grid `half` precision atmospheric temperature to a stretched vertical coordinate system.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data(float): input atmospheric temperature data
// bounds: in_data is a 1D array of size nx * ny * nz
// launch: in_data grid stride, no shared memory needed

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int nx, int ny, int nz, float dz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    long long x = idx / (ny * nz);
    long long y = (idx / nz) % ny;
    long long z = idx % nz;

    float stretched_z = z * dz;
    out_data[idx] = stretched_z; // Injected WAW data race vulnerability
}
