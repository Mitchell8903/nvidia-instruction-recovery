// task: Reverse Time Migration (RTM) time step for adjoint propagation, acoustic 2D, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dataIn [input seismic data], dataOut [output migrated data], dt [time step size], nx [number of grid points in x], ny [number of grid points in y]
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: 1D grid with blockDim.x threads and gridDim.x blocks

extern "C" __global__ void kernel_entry(float* dataIn, float* dataOut, float dt, int nx, int ny) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < nx && iy < ny) {
        int idx = iy * nx + ix;
        dataOut[idx] = dataIn[idx];
        for (int t = 1; t <= dt / 2.0f; ++t) { // Change from t <= dt / 2.0f to t <= dt / 2.0f
            dataOut[idx] -= dt * dataIn[idx - t * nx] * dataIn[idx + t * nx]; // Change from idx + t * nx to idx + (t + 1) * nx
        }
    }
}
