// task: Update temperature field using implicit time stepping (double, 7-point stencil, solve)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* __restrict__ temp_in, double* __restrict__ temp_out, int nx, int ny) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < nx && idy < ny) {
        const int i = static_cast<int>(idx);
        const int j = static_cast<int>(idy);

        double sum = 0.0;
        for (int di = -3; di <= 3; ++di) {
            for (int dj = -3; dj <= 3; ++dj) {
                int ii = i + di;
                int jj = j + dj;

                if (ii >= 0 && ii < nx && jj >= 0 && jj < ny) {
                    sum += temp_in[ii * ny + jj]; // Race condition here
                }
            }
        }

        __syncthreads(); // Missing synchronization

        temp_out[idx * ny + idy] = sum / 49.0;
    }
}
