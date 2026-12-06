// task: Compute heat of solution for injected components (double, source term)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   T: double* - temperature field; dTdx: double* - x-derivative of temperature;
//         dydt: double* - y-derivative of temperature; dt: double - time step;
// bounds: Global size is (nx, ny), shared memory is 1D array sm[256]
// launch: Grid stride loop over (nx, ny) with block size (256, 1)
extern "C" __global__ void kernel_entry(double* T, double* dTdx, double* dydt, double dt, int nx, int ny) {
    extern __shared__ double sm[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    if (x < nx && y < ny) {
        int idx = y * nx + x;
        double currentTemp = T[idx];
        double ddx = dTdx[idx];
        double ddy = dydt[idx];

        sm[threadIdx.x] = currentTemp + dt * (ddx + ddy);  // Injected WAW race here
    }

    __syncthreads();

    if (threadIdx.x < 256) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y;

        if (x < nx && y < ny) {
            int idx = y * nx + x;
            T[idx] = sm[threadIdx.x];  // Injected WAW race here
        }
    }
}
