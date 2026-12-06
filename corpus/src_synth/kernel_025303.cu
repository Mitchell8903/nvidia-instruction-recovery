// task: General: Convert coordinates from Cartesian to spherical (float)
// injection_type: oob_write

// args:   in_coords: input 3D Cartesian coordinates (x, y, z)
// bounds: none
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* out_spherical, const float* in_coords, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_points)) return;

    const float& x = in_coords[idx * 3];
    const float& y = in_coords[idx * 3 + 1];
    const float& z = in_coords[idx * 3 + 2];

    float r = sqrtf(x * x + y * y + z * z);
    float theta = atan2f(y, x);
    float phi = acosf(z / r);

    out_spherical[idx * 3] = r;
    out_spherical[idx * 3 + 1] = theta; // OOB write here
    out_spherical[idx * 3 + 2] = phi;
}
