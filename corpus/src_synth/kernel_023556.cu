// task: 2D FVM with MUSCL reconstruction (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u_in [input velocity field], u_out [output reconstructed velocities], dx [grid spacing], dt [time step]
// bounds: u_in is 2D with boundaries, u_out is same size as u_in
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

__device__ double muscl_reconstruct(double v_L, double v_R) {
    double alpha = fmin(fmax((v_R - 0.5), 0.0), 1.0);
    double beta = fmin(fmax((0.5 - v_L), 0.0), 1.0);
    return v_L * (1 + alpha) - v_R * (1 - beta);
}

extern "C" __global__ void kernel_entry(double* u_in, double* u_out, double dx, double dt, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;

    // Gather neighboring values
    double u_nw = u_in[idx - width - 1];
    double u_ne = u_in[idx - width + 1];
    double u_w = u_in[idx - 1];
    double u_e = u_in[idx + 1];
    double u_sw = u_in[idx + width - 1];
    double u_se = u_in[idx + width + 1];

    // Apply MUSCL reconstruction
    double v_nw = muscl_reconstruct(u_w, u_e);
    double v_ne = muscl_reconstruct(u_e, u_e);
    double v_sw = muscl_reconstruct(u_w, u_w);
    double v_se = muscl_reconstruct(u_e, u_w);

    // Compute reconstructed velocity
    __syncthreads(); // Remove the synchronization barrier here

    u_out[idx] = (v_nw + v_ne + v_sw + v_se) * 0.5;
}
