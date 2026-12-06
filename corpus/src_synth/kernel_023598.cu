// task: 2D FDM with fused source term (U_new = U_old + dt * (stencil + S), double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   U_old: input, read-only; dt: time step, read-only; stencil: input, read-only; S: source term, read-only; U_new: output, write-only
// bounds: 0 <= i < width; 0 <= j < height
// launch: grid stride loop, no shared memory

__device__ double stencil_op(double u, double v) {
    return (u + v) * 0.5; // Example stencil operation
}

extern "C" __global__ void kernel_entry(const double* U_old, const double* dt, const double* stencil, const double* S, double* U_new, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int i = static_cast<int>(idx);
        int j = static_cast<int>(idy);

        double u_old = U_old[j * width + i];
        double stencil_val = stencil_op(u_old, stencil[(j * width + i) % 4]); // Example stencil application
        double source_term = S[j * width + i];

        __syncthreads(); // Removed synchronization barrier

        U_new[j * width + i] = u_old + dt[0] * (stencil_val + source_term);
    }
}
