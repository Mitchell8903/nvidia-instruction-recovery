// task: FDTD 2D update for non-linear medium using double precision (double)
// injection_type: war_data_race

// args:   in: input field, out: output field, medium: medium properties, dt: time step, dx: spatial step
// bounds: in/out are 2D arrays with dimensions [ny][nx], medium is a 1D array with length nx
// launch: gridDim.x = (nx + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(double* in, double* out, const double* medium, double dt, double dx) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long nx = blockDim.x * gridDim.x;

    if (i < nx - 1) {
        double k = medium[i];
        double u_i = in[i];
        double u_ip1 = in[i + 1];

        out[i] = u_i + dt / dx * (u_ip1 - u_i); // Read before write
        out[i] = k * out[i] * out[i]; // Write without barrier
    }
}
