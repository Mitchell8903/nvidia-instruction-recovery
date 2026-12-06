// task: Apply sponge layer boundary condition for 3D velocity field (float).
// injection_type: oob_write

// args:   vel_field_ptr: pointer to the velocity field, dimensions: int3 dimensions, boundary_width: int
// bounds: dimensions must be positive, boundary_width must be less than or equal to half of each dimension
// launch: grid stride loop over the entire 3D volume, block size of (16, 16, 16) recommended

extern "C" __global__ void kernel_entry(float* vel_field_ptr, int* dimensions, int boundary_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    long long linear_idx = (long long)idx + (long long)idy * dimensions[0] + (long long)idz * dimensions[0] * dimensions[1];

    // Injected OOB WRITE vulnerability
    vel_field_ptr[linear_idx + 1] = 0.0f; // Shift index by +1

    if (idx < boundary_width || idx >= dimensions[0] - boundary_width ||
        idy < boundary_width || idy >= dimensions[1] - boundary_width ||
        idz < boundary_width || idz >= dimensions[2] - boundary_width) {
        vel_field_ptr[linear_idx] = 0.0f;
    }
}
