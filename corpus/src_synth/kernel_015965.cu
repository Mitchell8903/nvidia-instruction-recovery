// task: Apply a wall boundary condition to a 2D velocity component (float).
// injection_type: safe

// args:   inVel: input velocity array, outVel: output velocity array, nx: grid size x, ny: grid size y
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: (nx+blockSizeX-1)/blockSizeX, (ny+blockSizeY-1)/blockSizeY, 1

extern "C" __global__ void kernel_entry(float* inVel, float* outVel, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= nx || j >= ny) return; // Bounds check

    if (i == 0) {
        outVel[j * nx + i] = inVel[j * nx + i]; // Left boundary
    } else if (i == nx - 1) {
        outVel[j * nx + i] = inVel[j * nx + i]; // Right boundary
    } else {
        outVel[j * nx + i] = inVel[j * nx + i];
    }

    if (j == 0) {
        outVel[j * nx + i] = inVel[j * nx + i]; // Bottom boundary
    } else if (j == ny - 1) {
        outVel[j * nx + i] = inVel[j * nx + i]; // Top boundary
    }
}
