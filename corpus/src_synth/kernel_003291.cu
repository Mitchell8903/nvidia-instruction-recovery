// task: Evaluate Translucency BRDF for thin objects (float3, backface shading)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_pos - position of fragment in object space (float3)
//        in_normal - normal at fragment in object space (float3)
//        in_view_dir - view direction in object space (float3)
//        in_light_dir - light direction in object space (float3)
// bounds: None
// launch: None

extern "C" __global__ void kernel_entry(
    const float* in_pos, 
    const float* in_normal, 
    const float* in_view_dir, 
    const float* in_light_dir,
    float* out_brdf) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Check bounds
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Extract input data
    float3 pos = {in_pos[idx * 3], in_pos[idx * 3 + 1], in_pos[idx * 3 + 2]};
    float3 normal = {in_normal[idx * 3], in_normal[idx * 3 + 1], in_normal[idx * 3 + 2]};
    float3 view_dir = {in_view_dir[idx * 3], in_view_dir[idx * 3 + 1], in_view_dir[idx * 3 + 2]};
    float3 light_dir = {in_light_dir[idx * 3], in_light_dir[idx * 3 + 1], in_light_dir[idx * 3 + 2]};

    // Normalize vectors
    float normal_len = sqrtf(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
    float view_dir_len = sqrtf(view_dir.x * view_dir.x + view_dir.y * view_dir.y + view_dir.z * view_dir.z);
    float light_dir_len = sqrtf(light_dir.x * light_dir.x + light_dir.y * light_dir.y + light_dir.z * light_dir.z);

    normal.x /= normal_len;
    normal.y /= normal_len;
    normal.z /= normal_len;

    view_dir.x /= view_dir_len;
    view_dir.y /= view_dir_len;
    view_dir.z /= view_dir_len;

    light_dir.x /= light_dir_len;
    light_dir.y /= light_dir_len;
    light_dir.z /= light_dir_len;

    // Calculate the diffuse term
    float diff = fmaxf(normal.x * light_dir.x + normal.y * light_dir.y + normal.z * light_dir.z, 0.0f);

    // Calculate the specular term (simple BRDF for thin objects)
    float spec = powf(fmaxf(view_dir.x * (-normal.x * light_dir.x + normal.y * light_dir.y + normal.z * light_dir.z), 0.0f), 32.0f);

    // Output the result
    out_brdf[idx] = diff + spec;
}
