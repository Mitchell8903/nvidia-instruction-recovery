// task: Trajectory re-centering (float, subtract center of mass)
// injection_type: safe

#include <cuda_runtime.h>

// args:   traj_ptr: float pointer to trajectory data, n_points: number of points in the trajectory, center_of_mass: float array with the center of mass coordinates
// bounds: 0 <= i < n_points for trajectory access, 0 <= j < 3 for center_of_mass access
// launch: gridDim.x * blockDim.x >= n_points

extern "C" __global__ void kernel_entry(float* traj_ptr, int n_points, float* center_of_mass) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_points) {
        for (int j = 0; j < 3; ++j) {
            traj_ptr[idx * 3 + j] -= center_of_mass[j];
        }
    }
}
