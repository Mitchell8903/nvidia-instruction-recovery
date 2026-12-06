// task: Compute texture coordinates (float2) for projection mapping onto a plane
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x_in: input x coordinates in global memory, float*
//         y_in: input y coordinates in global memory, float*
//         z_in: input z coordinates in global memory, float*
//         tx_out: output texture coordinates in global memory, float2*
//         plane_origin_x: plane origin x coordinate, float
//         plane_origin_y: plane origin y coordinate, float
//         plane_normal_x: plane normal x component, float
//         plane_normal_y: plane normal y component, float
//         plane_normal_z: plane normal z component, float
// bounds: None
// launch: None

__device__ float2 compute_texture_coords(float x, float y, float z,
                                         float plane_origin_x, float plane_origin_y,
                                         float plane_normal_x, float plane_normal_y,
                                         float plane_normal_z) {
    // Compute the vector from the plane origin to the point (x, y, z)
    float dx = x - plane_origin_x;
    float dy = y - plane_origin_y;

    // Project this vector onto the plane normal to get the texture coordinates
    float u = dx * plane_normal_x + dy * plane_normal_y;
    float v = z;  // Assuming the plane is parallel to the XY plane

    return make_float2(u, v);
}

extern "C" __global__ void kernel_entry(float* x_in, float* y_in, float* z_in,
                                       float2* tx_out,
                                       float plane_origin_x, float plane_origin_y,
                                       float plane_normal_x, float plane_normal_y,
                                       float plane_normal_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    tx_out[idx + 1] = compute_texture_coords(x_in[idx], y_in[idx], z_in[idx],
                                          plane_origin_x, plane_origin_y,
                                          plane_normal_x, plane_normal_y,
                                          plane_normal_z);  // Out-of-bounds write
}
