// task: Fused QKV projection and add positional encoding for half precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float2 addPE(float2 qkv_elem, float2 pe_elem) {
    return make_float2(qkv_elem.x + pe_elem.x, qkv_elem.y + pe_elem.y);
}

extern "C" __global__ void kernel_entry(float2* qkv_data, float2* pe_data, float2* output_data, int qkv_dim0, int qkv_dim1, int qkv_dim2) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= qkv_dim0 || idy >= qkv_dim1 || idz >= qkv_dim2) {
        return;
    }

    const int linear_idx = idx + idy * qkv_dim0 + idz * qkv_dim0 * qkv_dim1;
    const float2 qkv_elem = qkv_data[linear_idx];
    __syncthreads(); // Removed to introduce race
    const float2 pe_elem = pe_data[idz];

    output_data[linear_idx] = addPE(qkv_elem, pe_elem);
}
