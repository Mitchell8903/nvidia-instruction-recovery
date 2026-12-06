// task: Evaluate `float` ocean surface momentum flux curl.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float3 compute_curl(float u, float v, float w, float dx, float dy, float dz) {
    float3 curl;
    curl.x = (v * dz - w * dy);
    curl.y = (w * dx - u * dz);
    curl.z = (u * dy - v * dx);
    return curl;
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* w,
                                        float* output,
                                        int nx, int ny, int nz,
                                        float dx, float dy, float dz) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    float3 curl = compute_curl(u[k * nx * ny + j * nx + i],
                              v[k * nx * ny + j * nx + i],
                              w[k * nx * ny + j * nx + i],
                              dx, dy, dz);

    output[k * nx * ny + j * nx + i + 1] = curl.z; // Assuming z-component is the desired output
}
