// task: Sample direct lighting rays for multiple area lights (float3, MIS)
// injection_type: oob_write

// args:   rays_out: output array for sampled rays
// bounds: N lights, M samples per light, width*height pixels
// launch: grid size (width*height), block size (1,1,1)

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* rays_out, const float3* lights, int num_lights, int samples_per_light, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;
    int light_idx = blockIdx.y;
    if (light_idx >= num_lights) return;

    // Sample rays from the area light
    float u = (threadIdx.x + 0.5f) / blockDim.x;
    float v = (threadIdx.y + 0.5f) / blockDim.y;
    int sample_idx = blockIdx.z * blockDim.z + threadIdx.z;
    if (sample_idx >= samples_per_light) return;

    // Compute ray direction using light area coordinates
    float3 light_dir = lights[light_idx];
    rays_out[idx] = make_float3(u, v, 0.0f); // Simplified for example

    // Introduce out-of-bounds write vulnerability
    rays_out[idx + 1] = make_float3(0.0f, 0.0f, 0.0f);
}
