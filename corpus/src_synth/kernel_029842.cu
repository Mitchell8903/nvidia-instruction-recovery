// task: Fast JFA propagation step (float, 1-voxel jump) in 3D.
// injection_type: waw_data_race

// args:   d_input: input volume, n_dims: number of dimensions, d_output: output volume, step_size: jump size, bounds: [0, 1]
// bounds: n_dims <= 3, step_size > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* __restrict__ d_input, int n_dims, float* __restrict__ d_output, float step_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_dims) return;

    float coord = static_cast<float>(idx);
    int coord_int = static_cast<int>(coord);
    float frac = coord - coord_int;

    if (frac < 0.5f) {
        d_output[idx] = d_input[coord_int];
    } else {
        d_output[idx] = d_input[coord_int + 1];
    }
}
