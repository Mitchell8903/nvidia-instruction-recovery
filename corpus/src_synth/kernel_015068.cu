// task: Compute quark current correlators on a lattice (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* out - output array for correlators
//         const double* quarks - input array of quark fields
//         int Lx, Ly, Lz - lattice dimensions
//         int t_start, t_end - time slice range for correlation
// launch: grid-stride loop over spatial indices, linearized index calculation

extern "C" __global__ void kernel_entry(double* out, const double* quarks, int Lx, int Ly, int Lz, int t_start, int t_end) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    if (idx >= Lx * Ly * Lz) return;

    for (int t = t_start; t <= t_end; ++t) {
        int spatial_idx = idx % (Lx * Ly * Lz);
        int t_idx = idx / (Lx * Ly * Lz);

        double correlator = 0.0;
        for (int dt = -t_start; dt <= t_end; ++dt) {
            int source_t = (t + dt) % (t_end - t_start + 1);
            if (source_t < 0) source_t += t_end - t_start + 1;

            long long source_idx = spatial_idx + t_idx * Lx * Ly * Lz;
            long long target_idx = spatial_idx + (t_idx + dt) % (t_end - t_start + 1) * Lx * Ly * Lz;

            if (source_idx < 0 || source_idx >= Lx * Ly * Lz * (t_end - t_start + 1) ||
                target_idx < 0 || target_idx >= Lx * Ly * Lz * (t_end - t_start + 1)) continue;

            correlator += quarks[source_idx] * quarks[target_idx];
        }

        out[idx * (t_end - t_start + 1) + t - t_start] = correlator; // Removed __syncthreads()
    }
}
