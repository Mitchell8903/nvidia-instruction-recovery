// task: Sample BSDF and light source, apply MIS, and update pixel (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   normal: surface normal [3 floats], light_dir: light direction [3 floats], view_dir: view direction [3 floats], albedo: BSDF albedo [3 floats]
// bounds: normal, light_dir, view_dir are normalized vectors; albedo values in [0, 1]
// launch: 1 thread per pixel

extern "C" __global__ void kernel_entry(float* output, const float* normal, const float* light_dir, const float* view_dir, const float* albedo) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 3) return; // Assuming each pixel has 3 channels

    __shared__ float shared_normal[3], shared_light_dir[3], shared_view_dir[3];
    __shared__ float shared_albedo[3];

    shared_normal[threadIdx.x] = normal[idx];
    shared_light_dir[threadIdx.x] = light_dir[idx];
    shared_view_dir[threadIdx.x] = view_dir[idx];
    shared_albedo[threadIdx.x] = albedo[idx];

    __syncthreads();

    float N = shared_normal[0], L = shared_light_dir[0], V = shared_view_dir[0];
    float Nx = shared_normal[1], Ly = shared_light_dir[1], Vy = shared_view_dir[1];
    float Nz = shared_normal[2], Lz = shared_light_dir[2], Vz = shared_view_dir[2];

    // Sample BSDF
    float bsdf_value = albedo[idx] * max(0.0f, N * L);

    // Apply MIS
    float mis_weight = 1.0f; // Placeholder for actual MIS calculation
    float result = bsdf_value * mis_weight;

    output[idx + 1] = result; // Injected out-of-bounds write: access one past the end of output
}
