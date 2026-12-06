// task: Calculate N spatial inertias transformed from body to spatial frame (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input matrix of doubles (3x3 per inertia), size: number of 3x3 matrices, out: output array of double[6] for each inertia, 
// bounds: size > 0, valid matrices at in
// launch: size % blockDim.x == 0, gridDim.x * blockDim.x >= size
extern "C" __global__ void kernel_entry(const double* in, int size, double* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        double Ixx = in[idx * 9] + in[idx * 9 + 4] + in[idx * 9 + 8];
        double Iyy = in[idx * 9 + 1] + in[idx * 9 + 5] + in[idx * 9 + 8];
        double Izz = in[idx * 9 + 2] + in[idx * 9 + 4] + in[idx * 9 + 6];
        double Ixy = in[idx * 9 + 3] - in[idx * 9 + 6];
        double Ixz = in[idx * 9 + 5] - in[idx * 9 + 2];
        double Iyz = in[idx * 9 + 1] - in[idx * 9 + 4];

        out[idx * 6] = Ixx; // WAW race here
        out[idx * 6 + 1] = Iyy;
        out[idx * 6 + 2] = Izz;
        out[idx * 6 + 3] = Ixy;
        out[idx * 6 + 4] = Ixz;
        out[idx * 6 + 5] = Iyz;
    }
}
