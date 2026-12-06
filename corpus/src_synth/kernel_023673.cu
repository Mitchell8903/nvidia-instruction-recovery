// task: 3D Wave equation explicit solver using shared memory for halo (double)
// injection_type: oob_write

#include <cuda_runtime.h>

#define WIDTH 1024
#define HEIGHT 1024
#define DEPTH 1024

extern "C" __global__ void kernel_entry(
    double *u,
    double *u_old,
    const int width,
    const int height,
    const int depth,
    const double dx,
    const double dy,
    const double dz,
    const double dt
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        double laplacian = 0.0;

        // Compute laplacian using halo points
        if (x > 0) laplacian += u_old[(z * height + y) * width + x - 1] * (-1.0);
        if (x < width - 1) laplacian += u_old[(z * height + y) * width + x + 1] * (-1.0);
        if (y > 0) laplacian += u_old[(z * height + y - 1) * width + x] * (-1.0);
        if (y < height - 1) laplacian += u_old[(z * height + y + 1) * width + x] * (-1.0);
        if (z > 0) laplacian += u_old[((z - 1) * height + y) * width + x] * (-1.0);
        if (z < depth - 1) laplacian += u_old[((z + 1) * height + y) * width + x] * (-1.0);

        // Update u using the explicit scheme
        u[(z * height + y) * width + x] = u_old[(z * height + y) * width + x] + dt * laplacian;
    }
}
