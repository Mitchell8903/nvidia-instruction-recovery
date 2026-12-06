// task: 2D explicit RK4 for Heat equation (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* u_old - input array of solution at t
// bounds: u_old is a 2D array with dimensions MxN
// launch: grid-stride loop, each thread handles one element in u_old

__device__ void rk4(double& u_new, const double& u_old, const double& h, const double& k) {
    double k1 = k * (u_old);
    double k2 = k * (u_old + 0.5 * h * k1);
    double k3 = k * (u_old + 0.5 * h * k2);
    double k4 = k * (u_old + h * k3);
    u_new = u_old + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4);
}

extern "C" __global__ void kernel_entry(double* u_old, double* u_new, const int M, const int N, const double h, const double k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        int row = idx / N;
        int col = idx % N;

        // Boundary conditions
        double left = (col == 0) ? 0.0 : u_old[idx - 1];
        double right = (col == N - 1) ? 0.0 : u_old[idx + 1];
        double top = (row == 0) ? 0.0 : u_old[idx - N];
        double bottom = (row == M - 1) ? 0.0 : u_old[idx + N];

        // RK4 update
        rk4(u_new[idx], u_old[idx], h, k);
    }
}
