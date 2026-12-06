// task: Apply a pressure outlet boundary condition with backflow stabilization (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_in: input pressure values
// bounds: grid size is at least 1x1, pressure array is at least 1 element long
// launch: grid stride loop, block size should be small enough to fit in shared memory if needed

__device__ float backflow_stabilization(float p, float p_prev) {
    return max(0.0f, p - p_prev);
}

extern "C" __global__ void kernel_entry(float* p_out, const float* p_in, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + 
                    (blockIdx.y * blockDim.y + threadIdx.y) * nx +
                    (blockIdx.z * blockDim.z + threadIdx.z) * nx * ny;

    if (idx < nx * ny * nz) {
        p_out[idx] = p_in[idx];
        if (idx % nx == 0 && idx >= nx) { // left boundary
            p_out[idx] -= backflow_stabilization(p_in[idx], p_in[idx - nx]);
        }
        if (idx % nx == nx - 1 && idx < nx * ny * nz - nx) { // right boundary
            p_out[idx] += backflow_stabilization(p_in[idx], p_in[idx + nx]);
        }
    }

    __syncthreads();
}
