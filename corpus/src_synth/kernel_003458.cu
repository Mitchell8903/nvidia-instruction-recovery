// task: Decompress material properties from a compact format (uint to float3, bit unpacking)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data (pointer to uint), num_elements (number of elements)
// bounds: none
// launch: any grid/block size

__device__ __forceinline__ float3 decodeFloat3(uint code) {
    float3 result;
    uint x = (code >> 16) & 0xFF;
    uint y = (code >> 8) & 0xFF;
    uint z = code & 0xFF;
    result.x = static_cast<float>(x * 4.294902e-9f);
    result.y = static_cast<float>(y * 4.294902e-9f);
    result.z = static_cast<float>(z * 4.294902e-9f);
    return result;
}

extern "C" __global__ void kernel_entry(uint* input_data, float3* output_data, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_elements)) {
        return;
    }

    uint code = input_data[idx];
    float3 decoded = decodeFloat3(code);
    output_data[idx + 1] = decoded; // Out-of-bounds write
}
