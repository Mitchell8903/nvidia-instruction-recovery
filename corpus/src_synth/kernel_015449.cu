// task: Compute `double` electric field from scalar potential using finite differences.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pot - input potential array, dimX - grid size in X, dimY - grid size in Y
// bounds: pot is 2D array with padding on both sides
// launch: (dimX+1)*(dimY+1), 1 block per thread

__device__ double computeField(double* pot, int dimX, int dimY, int x, int y) {
    __shared__ double sh_pot[3][3];
    int idx = threadIdx.x + 1;
    int idy = threadIdx.y + 1;

    if (idx > 0 && idx < dimX+1 && idy > 0 && idy < dimY+1) {
        sh_pot[idx][idy] = pot[(dimX+2)*(idy-1) + (idx-1)];
    }

    // Removed __syncthreads()

    double Ex, Ey;
    if (idx > 1 && idx <= dimX && idy > 1 && idy <= dimY) {
        Ex = (sh_pot[idx+1][idy] - sh_pot[idx-1][idy]) / 2.0;
        Ey = (sh_pot[idx][idy+1] - sh_pot[idx][idy-1]) / 2.0;
    } else {
        Ex = 0.0;
        Ey = 0.0;
    }

    return Ex * Ey;
}

extern "C" __global__ void kernel_entry(double* pot, double* field, int dimX, int dimY) {
    int x = blockIdx.x + threadIdx.x;
    int y = blockIdx.y + threadIdx.y;

    if (x < dimX && y < dimY) {
        double Ef = computeField(pot, dimX, dimY, x, y);
        field[y*dimX + x] = Ef;
    }
}
