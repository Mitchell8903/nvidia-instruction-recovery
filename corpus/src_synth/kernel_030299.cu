// task: FDTD 3D magnetic field initialisation (float)
// injection_type: oob_read

// args:   ptr_field: pointer to 3D magnetic field array
// bounds: grid size must be equal to simulation domain size
// launch: [nx, ny, nz], [1, 1, 1]

extern "C" __global__ void kernel_entry(float* ptr_field) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    // bounds check
    if (idx >= gridDim.x || idy >= gridDim.y || idz >= gridDim.z) {
        return;
    }

    // compute linear index
    long long linear_index = idx + static_cast<long long>(idy) * gridDim.x + static_cast<long long>(idz) * gridDim.x * gridDim.y;

    // initialize magnetic field (example: set to zero)
    ptr_field[linear_index] = 0.0f;  // OOB read vulnerability here
}
