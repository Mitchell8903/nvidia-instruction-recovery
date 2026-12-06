// task: Cone-beam FBP backprojection, half, trilinear interpolation, using warp-level sums
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   proj_data (input projection data), vol_dim (volume dimensions), det_dim (detector dimensions), sino_dim (sinogram dimensions), sino_offset (sinogram offset), output (output volume)
// bounds: proj_data is [sino_dim.z * sino_dim.y], vol_dim is [z, y, x], det_dim is [y, x], sino_dim is [z, y, x]
// launch: 3D grid with dimensions [vol_dim.x / blockDim.x, vol_dim.y / blockDim.y, vol_dim.z], block size [blockDim.x, blockDim.y, 1]

__device__ float interpolate(float a, float b, float t) {
    return (1 - t) * a + t * b;
}

extern "C" __global__ void kernel_entry(const float* proj_data, const int3& vol_dim, const int2& det_dim, const int3& sino_dim, const int3& sino_offset, float* output) {
    const long long vol_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long vol_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (vol_idx >= vol_dim.z || vol_y >= vol_dim.y) return;

    const long long proj_start = sino_offset.z * sino_dim.y + sino_offset.y;
    float sum = 0.0f, weight = 0.0f;

    for (int z = 0; z < det_dim.x; ++z) {
        for (int y = 0; y < det_dim.y; ++y) {
            const long long proj_idx = proj_start + z * sino_dim.y + y;
            const float val = proj_data[proj_idx];
            if (val == 0.0f) continue;

            const float dx = interpolate(0.0f, det_dim.x - 1.0f, z);
            const float dy = interpolate(0.0f, det_dim.y - 1.0f, y);

            const int x1 = __float2int_rd(dx), x2 = __float2int_ru(dx);
            const int y1 = __float2int_rd(dy), y2 = __float2int_ru(dy);

            float w11 = (x2 - dx) * (y2 - dy);
            float w12 = (x2 - dx) * (dy - y1);
            float w21 = (dx - x1) * (y2 - dy);
            float w22 = (dx - x1) * (dy - y1);

            if (w11 > 0.0f) sum += val * w11, weight += w11;
            if (w12 > 0.0f) sum += val * w12, weight += w12;
            if (w21 > 0.0f) sum += val * w21, weight += w21;
            if (w22 > 0.0f) sum += val * w22, weight += w22;
        }
    }

    __shared__ float s_sum[32];
    int tx = threadIdx.x & 31;
    s_sum[tx] = sum / weight;

    if (threadIdx.x < 16) __syncthreads(); // Introduce divergent barrier

    for (int i = 16; i > 0; i >>= 1) {
        if (tx < i) s_sum[tx] += s_sum[tx + i];
        __syncthreads();
    }

    if (tx == 0) atomicAdd(output + vol_idx * vol_dim.y + vol_y, s_sum[0]);
}
