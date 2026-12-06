// task: FDM for 1D Fokker-Planck equation (float)
// injection_type: oob_write

// args:   in_data[grid_size]: input data, out_data[grid_size]: output data
// bounds: grid_size > 0, dt > 0, dx > 0, D > 0
// launch: (grid_size + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int grid_size, float dt, float dx, float D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    float value = in_data[idx];
    float d_x_minus = (idx > 0) ? in_data[idx - 1] : value; // left boundary condition
    float d_x_plus = (idx < grid_size - 1) ? in_data[idx + 1] : value; // right boundary condition

    out_data[idx + 1] = value + dt * (-D * ((d_x_plus - 2.0f * value + d_x_minus) / dx)); // oob write
}
