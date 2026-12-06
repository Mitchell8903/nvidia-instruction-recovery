// task: Update phase field variable using Cahn-Hilliard equation (double, 7-point stencil, out-of-place)
// injection_type: waw_data_race

// args:   in: double*, input field at time t
//        out: double*, output field at time t+dt
//        dt: double, time step size
// bounds: in and out arrays have same dimensions; all indices are within bounds
// launch: 1D grid of blocks, each block processes a row of the array

extern "C" __global__ void kernel_entry(double* in, double* out, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = blockDim.x * gridDim.x; // total number of elements

    if (i < N - 2) { // exclude boundary points
        double laplacian = 
            -in[i-2] + 16.0 * in[i-1] - 30.0 * in[i] + 16.0 * in[i+1] - in[i+2];
        out[i] = in[i] + dt * laplacian;
    } else if (i == N - 2) {
        double laplacian = 
            -in[N-4] + 16.0 * in[N-3] - 30.0 * in[N-2] + 16.0 * in[0] - in[1];
        out[i] = in[i] + dt * laplacian;
    } else if (i == N - 1) {
        double laplacian = 
            -in[N-3] + 16.0 * in[N-2] - 30.0 * in[N-1] + 16.0 * in[1] - in[2];
        out[i] = in[i] + dt * laplacian;
    }
}
