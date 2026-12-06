// task: Inverse NMO correction to a gather, single precision, linear interpolation
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input gather data, out: Output NMO corrected data, dt: Time step, dx: Spatial step, depth: Depth values
// bounds: input/output size is (nz * nx), dt and dx are scalars, depth is of size (nx)
// launch: 1D block size is (32), grid size is (ceil(nx / 32))

__device__ float linear_interp(float a, float b, float t) {
    return a + t * (b - a);
}

extern "C" __global__ void kernel_entry(float* input, float* out, float dt, float dx, const float* depth, int nz, int nx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nx)) return;

    for (int iz = 0; iz < nz; ++iz) {
        long long input_idx = iz * nx + idx;
        float depth_val = depth[idx];
        int t = static_cast<int>(depth_val / dt);
        float frac = (depth_val - t * dt) / dt;

        if (t >= 1 && t < nx) {
            float val1 = input[input_idx - nx];
            float val2 = input[input_idx];
            // Inject WAW data race by removing the atomic operation
            out[input_idx] = linear_interp(val1, val2, frac);
        } else {
            out[input_idx] = input[input_idx];
        }
    }
}
