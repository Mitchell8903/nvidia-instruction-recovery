// task: Initialize 2D site data for a specific quadrant of a larger domain (float).
// injection_type: waw_data_race

// args:   float* sites - output array to store site data, int width - domain width, int height - domain height, int quad_x - quadrant x offset, int quad_y - quadrant y offset
// bounds: 0 <= quad_x < width / 2 and 0 <= quad_y < height / 2
// launch: (width / 2 + 31) / 32 * ((height / 2) + 31) / 32

extern "C" __global__ void kernel_entry(float* sites, int width, int height, int quad_x, int quad_y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width / 2 || idy >= height / 2) return;

    long long global_idx = static_cast<long long>(idy) * width + idx;
    sites[global_idx] = static_cast<float>(threadIdx.x); // Injected WAW race
}
