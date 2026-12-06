// task: FEM compute curl of vector field (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float3 curl(const float3& v) {
    // Dummy implementation for demonstration
    return make_float3(v.y, -v.x, 0);
}

extern "C" __global__ void kernel_entry(float* u_data, const float* v_data,
                                        int nx, int ny, int nz,
                                        float* curl_u, float* curl_v) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    long long index = i + nx * j + nx * ny * k;

    float3 v = {v_data[index], v_data[index + nx * ny * nz], v_data[index + 2 * nx * ny * nz]};
    float3 u = {u_data[index], u_data[index + nx * ny * nz], u_data[index + 2 * nx * ny * nz]};

    float3 curl_u_val = curl(u);
    float3 curl_v_val = curl(v);

    // Swap the order of the write and read operations
    curl_u[index + 2 * nx * ny * nz] = curl_u_val.z;
    curl_u[index + nx * ny * nz] = curl_u_val.y;
    curl_u[index] = curl_u_val.x;

    curl_v[index + 2 * nx * ny * nz] = curl_v_val.z;
    curl_v[index + nx * ny * nz] = curl_v_val.y;
    curl_v[index] = curl_v_val.x;
}
