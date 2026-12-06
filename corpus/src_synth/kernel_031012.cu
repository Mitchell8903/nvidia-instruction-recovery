// task: Compute time delays for Kirchhoff migration, double precision, source-receiver paths
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_coords - source coordinates (double[3] per source)
//         rcv_coords - receiver coordinates (double[3] per receiver)
//         times      - output array for time delays (double) per source-receiver pair
// bounds: src_coords and rcv_coords must have sufficient elements, indices are within bounds
// launch: gridDim.x * blockDim.x = number of sources
//         gridDim.y * blockDim.y = number of receivers
extern "C" __global__ void kernel_entry(
    const double* src_coords,
    const double* rcv_coords,
    double* times) {
    
    int src_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int rcv_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (src_idx < gridDim.x * blockDim.x && rcv_idx < gridDim.y * blockDim.y) {
        const double* src = &src_coords[src_idx * 3];
        const double* rcv = &rcv_coords[rcv_idx * 3];

        double dx = rcv[0] - src[0];
        double dy = rcv[1] - src[1];
        double dz = rcv[2] - src[2];

        double dist = sqrt(dx * dx + dy * dy + dz * dz);
        times[src_idx * gridDim.y * blockDim.y + rcv_idx] = dist;
    }
}
