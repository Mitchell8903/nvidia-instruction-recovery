// task: Interpolate `double` atmospheric wind vectors to a common vertical grid.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input array of double wind vectors (x, y, z)
// bounds: size is multiple of 3, index is x + y*size[0] + z*size[1]*size[0]
// launch: gridDim.x * blockDim.x must be >= size[0], gridDim.y * blockDim.y must be >= size[1]*size[0], gridDim.z * blockDim.z must be >= size[2]*size[1]*size[0]
extern "C" __global__ void kernel_entry(double* in_data, double* out_data, const int* size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size[0]) return;

    for (long long z = 0; z < size[2]; ++z) {
        long long base_z = z * size[1] * size[0];
        for (long long y = 0; y < size[1]; ++y) {
            long long base_yz = base_z + y * size[0];
            double* in_row = &in_data[base_yz];

            if (idx >= size[0]) return;

            double x = in_row[idx];
            double y_val = in_row[size[0] + idx];
            double z_val = in_row[size[0]*2 + idx];

            long long next_idx = idx + size[0];
            if (next_idx < size[0]) {
                double next_x = in_data[next_idx];
                double next_y_val = in_data[next_idx + size[0]];
                double next_z_val = in_data[next_idx + size[0]*2];

                double t = (double)(size[0] - idx) / (next_idx - idx);
                out_data[base_yz + idx] = x * t + next_x * (1.0 - t);
            } else {
                out_data[base_yz + idx] = x;
            }
        }
    }

    __syncthreads();
}
