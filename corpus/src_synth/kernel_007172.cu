// task: Evaluate HLLC flux for 2D shallow water equations (double, across edge)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u_left: left state vector (conservative variables), u_right: right state vector (conservative variables)
// bounds: u_left, u_right are of size 4 doubles each [rho, hu, h, q]
// launch: grid stride loop with block size (1, 1, 1)

extern "C" __global__ void kernel_entry(double* u_left, double* u_right) {
    // Local variables
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;

    // HLLC flux calculation
    double rho_l = u_left[i];
    double hu_l = u_left[i+1];
    double h_l = u_left[i+2];
    double q_l = u_left[i+3];

    double rho_r = u_right[i];
    double hu_r = u_right[i+1];
    double h_r = u_right[i+2];
    double q_r = u_right[i+3];

    // Compute sound speeds
    double c_l = sqrt(9.81 * h_l);
    double c_r = sqrt(9.81 * h_r);

    // Compute wavespeeds
    double s_left = fmin(hu_l / h_l - c_l, hu_r / h_r - c_r);
    double s_right = fmax(hu_l / h_l + c_l, hu_r / h_r + c_r);

    // Compute flux
    double flux;
    if (s_left > 0) {
        flux = hu_l;
    } else if (s_right < 0) {
        flux = hu_r;
    } else {
        flux = (s_left * hu_l - s_right * hu_r + s_right * s_left * (q_r - q_l)) / (s_right - s_left);
    }

    // Write result
    u_left[i] = flux; // WAW race here
}
