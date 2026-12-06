// task: Reconstruct G-buffer from packed `uint` data (uint to float4, bitwise operations)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   gbuffer_in: pointer to input packed uint data buffer, output: pointer to output float4 data buffer, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: width * height threads in a 1D grid

__device__ float4 unpackGBuffer(uint packed) {
    uint rgba = packed;
    float4 result;
    result.x = __int_as_float(rgba & 0xFF);
    result.y = __int_as_float((rgba >> 8) & 0xFF);
    result.z = __int_as_float((rgba >> 16) & 0xFF);
    result.w = __int_as_float((rgba >> 24) & 0xFF);
    return result;
}

extern "C" __global__ void kernel_entry(uint* gbuffer_in, float4* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < static_cast<long long>(width) && y < static_cast<long long>(height)) {
        uint packed = gbuffer_in[y * width + x];
        output[y * width + x] = unpackGBuffer(packed);
    }

    if (threadIdx.x % 2 == 0) { // Divergent branch
        __syncthreads();
    }
}
