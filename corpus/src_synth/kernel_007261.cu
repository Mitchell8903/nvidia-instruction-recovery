// task: Sum face fluxes into cell-centered residual (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - float array containing face fluxes, dimx - int representing grid width, dimy - int representing grid height
// bounds: dimx > 0, dimy > 0
// launch: (dimx + 1) * (dimy + 1), 1

__device__ void accumulate_flux(float* shared_flux, float& cell_resid, const float flux) {
    __shared__ float shared[2];

    int tid = threadIdx.x;
    if (tid == 0) {
        shared[tid] = flux;
    }
    __syncthreads();

    // WAW data race vulnerability introduced here
    if (tid == 0) {
        cell_resid = shared[tid]; // Plain non-atomic write instead of atomicAdd
    }
}

extern "C" __global__ void kernel_entry(float* data, float* residuals, int dimx, int dimy) {
    int i = blockIdx.x - 1;
    int j = blockIdx.y - 1;

    if (i < 0 || i >= dimx || j < 0 || j >= dimy) {
        return;
    }

    __shared__ float cell_flux[2];
    cell_flux[threadIdx.x] = 0.0f;

    // Sum up the fluxes from the four neighboring faces
    if (threadIdx.x == 0) {
        cell_flux[threadIdx.x] += data[(j * (dimx + 1)) + i]; // left face
        cell_flux[threadIdx.x] += data[(j * (dimx + 1)) + i + 1]; // right face
    }
    if (threadIdx.x == 1) {
        cell_flux[threadIdx.x] += data[(i + 1) + ((j + 1) * (dimx + 1))]; // top face
        cell_flux[threadIdx.x] += data[i + ((j + 1) * (dimx + 1))]; // bottom face
    }

    __syncthreads();

    float cell_resid = 0.0f;
    accumulate_flux(cell_flux, cell_resid, cell_flux[0]);
    accumulate_flux(cell_flux, cell_resid, cell_flux[1]);

    residuals[j * dimx + i] = cell_resid;
}
