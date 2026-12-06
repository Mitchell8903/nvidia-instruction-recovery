// task: JFA propagation (float, 1-voxel jump) in 3D, outputting `float4` (coords+ID).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input volume data, dims: dimensions of the volume, out: output buffer, start: starting position, step: jump steps in each dimension
// bounds: dims are positive, start and step components are within valid indices
// launch: grid-stride loop, variable block sizes

extern "C" __global__ void kernel_entry(float* data, int3 dims, float4* out, int3 start, int3 step) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dims.x * dims.y * dims.z) return;

    const int3 globalIdx = {start.x + idx % dims.x, start.y + (idx / dims.x) % dims.y, start.z + idx / (dims.x * dims.y)};
    
    // Bounds check
    if (globalIdx.x < 0 || globalIdx.x >= dims.x ||
        globalIdx.y < 0 || globalIdx.y >= dims.y ||
        globalIdx.z < 0 || globalIdx.z >= dims.z) {
        return;
    }

    const float4 voxel = {data[globalIdx.x + globalIdx.y * dims.x + globalIdx.z * dims.x * dims.y], 0, 0, 0}; // Assuming ID is always zero
    out[idx] = voxel;

    __syncthreads();
}
