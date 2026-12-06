// task: Update saturation using explicit finite volume method (float, flux calculation and update)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *saturation: Pointer to the saturation array
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: Grid size (nx/bsx, ny/bsy, nz), Block size (bsx, bsy, bsz)

__device__ float flux_update(float sat_prev, float sat_next, float dt, float dx) {
    return (sat_next - sat_prev) / dx * dt;
}

extern "C" __global__ void kernel_entry(
    float *saturation,
    const int nx, const int ny, const int nz,
    const float dt, const float dx
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < nx && j < ny && k < nz) {
        __shared__ float shared_sat[3];
        
        // Load neighboring cells into shared memory
        int idx = i + j * nx + k * nx * ny;
        shared_sat[1] = saturation[idx];

        if (i > 0) {
            shared_sat[0] = saturation[idx - 1];
        } else {
            shared_sat[0] = fminf(shared_sat[1], 1.0f);
        }

        if (i < nx - 1) {
            shared_sat[2] = saturation[idx + 1];
        } else {
            shared_sat[2] = fmaxf(shared_sat[1], 0.0f);
        }

        // Compute flux and update saturation
        float flux = flux_update(shared_sat[0], shared_sat[2], dt, dx);
        shared_sat[1] += flux;
        
        if (shared_sat[1] > 1.0f) {
            shared_sat[1] = 1.0f;
        } else if (shared_sat[1] < 0.0f) {
            shared_sat[1] = 0.0f;
        }
        
        saturation[idx] = shared_sat[1];
    }
}
