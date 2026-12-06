// task: Trilinear 3D interpolation for 3-channel `int16` volume with channel-wise scaling
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   volume_data: input 3D volume data of type int16, dimensions (nx, ny, nz)
//         scale_factors: scaling factors for each channel, size 3
//         output_data: output 3D interpolated volume data of type float, dimensions (nx, ny, nz)
// bounds: nx > 0, ny > 0, nz > 0
// launch: (nx/4) x (ny/4) x (nz/4), each thread processes a 4x4x4 block

__device__ __forceinline__ float interpolate(float v000, float v100, float v010, float v110,
                                            float v001, float v101, float v011, float v111,
                                            float u, float v, float w) {
    return (1 - u) * ((1 - v) * ((1 - w) * v000 + w * v001) + v * ((1 - w) * v100 + w * v101)) +
           u * ((1 - v) * ((1 - w) * v010 + w * v011) + v * ((1 - w) * v110 + w * v111));
}

extern "C" __global__ void kernel_entry(const int16_t* volume_data, const float* scale_factors, float* output_data,
                                        int nx, int ny, int nz) {
    const int ix = blockIdx.x * 4 + threadIdx.x;
    const int iy = blockIdx.y * 4 + threadIdx.y;
    const int iz = blockIdx.z * 4 + threadIdx.z;

    if (ix >= nx || iy >= ny || iz >= nz) return;

    const float u = (float)(ix - blockIdx.x * 4) / 4.0f;
    const float v = (float)(iy - blockIdx.y * 4) / 4.0f;
    const float w = (float)(iz - blockIdx.z * 4) / 4.0f;

    for (int ch = 0; ch < 3; ++ch) {
        const int offset = (iz * ny + iy) * nx + ix;
        const int scaled_offset = (int)(offset * scale_factors[ch]);

        float v000 = volume_data[scaled_offset];
        float v100 = volume_data[scaled_offset + 1];
        float v010 = volume_data[scaled_offset + nx];
        float v110 = volume_data[scaled_offset + nx + 1];

        __syncthreads(); // Remove this barrier

        float v001 = volume_data[scaled_offset + nz * nx * ny];
        float v101 = volume_data[scaled_offset + (nz + 1) * nx * ny + 1];
        float v011 = volume_data[scaled_offset + (nz + 1) * nx * ny + nx];
        float v111 = volume_data[scaled_offset + (nz + 1) * nx * ny + nx + 1];

        output_data[offset + ch] = interpolate(v000, v100, v010, v110, v001, v101, v011, v111, u, v, w);
    }
}
