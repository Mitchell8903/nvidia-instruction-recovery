// task: Trilinear 3D interpolation of vector3f volume
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   volData - float* pointer to 3D volume data (linearized)
//         x, y, z - coordinates at which to interpolate
// bounds: volData is a cube of dimensions nx * ny * nz
// launch: (nx + 1) * (ny + 1) * (nz + 1) threads

extern "C" __global__ void kernel_entry(float* volData, float x, float y, float z, int nx, int ny, int nz) {
    // Compute linear indices for the surrounding points
    int ix = __float2int_rn(x);
    int iy = __float2int_rn(y);
    int iz = __float2int_rn(z);

    // Bounds check
    if (ix < 0 || ix >= nx-1 || iy < 0 || iy >= ny-1 || iz < 0 || iz >= nz-1) {
        return;
    }

    // Compute fractional parts for interpolation
    float fx = x - ix;
    float fy = y - iy;
    float fz = z - iz;

    // Initialize result vector
    float3 result = make_float3(0.0f, 0.0f, 0.0f);

    // Trilinear interpolation
    for (int k = 0; k <= 1; ++k) {
        for (int j = 0; j <= 1; ++j) {
            for (int i = 0; i <= 1; ++i) {
                float weight = (1.0f - fx) * i + fx * (i + 1);
                weight *= (1.0f - fy) * j + fy * (j + 1);
                weight *= (1.0f - fz) * k + fz * (k + 1);

                // Compute index of surrounding point
                int idx = iz * nx * ny + iy * nx + ix + i + j * nx + k * nx * ny;

                // Accumulate weighted value
                result.x += volData[idx] * weight;
            }
        }
    }

    // Store result (assuming output is handled outside the kernel)
}
