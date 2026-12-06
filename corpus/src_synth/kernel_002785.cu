// task: Generate rays for subsurface scattering using a BSSRDF model (float4 hit_point, float3 normal, float mean_free_path).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4 *output_rays, float4 hit_point, float3 normal, float mean_free_path) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    output_rays[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
