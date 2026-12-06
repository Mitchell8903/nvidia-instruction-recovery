// task: Trilinear 3D volume interpolation with fused add-to-target (atomic float addition)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_data - input 3D volume data, dimX, dimY, dimZ - dimensions of the input volume, 
//         target_coords - array of target coordinates to interpolate, num_targets - number of target points,
//         output - output array to store interpolated values
// bounds: target_coords are within [0, dimX-1), [0, dimY-1), [0, dimZ-1)
// launch: One block per point in target_coords with threads equal to the volume resolution

extern "C" __global__ void kernel_entry(float* src_data, int dimX, int dimY, int dimZ, float* target_coords, int num_targets, float* output) {
    const int idx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.y * gridDim.x;
    if (idx >= num_targets) return;

    float x = target_coords[idx * 3];
    float y = target_coords[idx * 3 + 1];
    float z = target_coords[idx * 3 + 2];

    int xi = __float2int_rd(x);
    int yi = __float2int_rd(y);
    int zi = __float2int_rd(z);

    float xfrac = x - xi;
    float yfrac = y - yi;
    float zfrac = z - zi;

    float val = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = xi + dx;
                int ny = yi + dy;
                int nz = zi + dz;

                if (nx >= 0 && nx < dimX && ny >= 0 && ny < dimY && nz >= 0 && nz < dimZ) {
                    float weight = (1.0f - xfrac - dx) * (1.0f - yfrac - dy) * (1.0f - zfrac - dz);
                    val += src_data[nz * dimX * dimY + ny * dimX + nx] * weight;
                }
            }
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    atomicAdd(output + idx, val);
}
