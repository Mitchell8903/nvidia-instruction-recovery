// task: FDM for 2D Vlasov equation (advection in velocity space, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inField: input field to advect, outField: output field after advection
// bounds: grid size is 2D, [0:nx-1] x [0:ny-1], stride is strideX for x and strideY for y
// launch: gridSize=(nx, ny), blockSize=(blockSizeX, blockSizeY)
extern "C" __global__ void kernel_entry(double* inField, double* outField, int nx, int ny, int strideX, int strideY) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    const long long linearIdx = idy * strideY + idx;

    __shared__ double sharedIn[32][32];

    // Load data into shared memory
    sharedIn[threadIdx.x][threadIdx.y] = inField[linearIdx];
    __syncthreads();

    // Perform advection (simple forward Euler step for illustration)
    const double dx = 0.1;
    const double dy = 0.2;
    long long nextIdx = idx + dx, nextIdy = idy + dy;

    if (nextIdx >= nx) nextIdx = nx - 1;
    if (nextIdy >= ny) nextIdy = ny - 1;

    outField[linearIdx] = sharedIn[nextIdx][nextIdy]; // Injected OOB write: should be sharedIn[nextIdx][nextIdy % strideY]

    __syncthreads();
}
