// task: Compute forces based on a many-body potential (e.g., Tersoff, Stillinger-Weber) (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double compute_potential(double r, const double* params) {
    // Placeholder for potential computation
    return params[0] * exp(-params[1] * r);
}

__device__ void compute_force(double ri[3], double rj[3], double massi, double massj, const double* pot_params, double forcei[3]) {
    double rij[3];
    for (int d = 0; d < 3; ++d) rij[d] = ri[d] - rj[d];
    
    double dist2 = 0.0;
    for (int d = 0; d < 3; ++d) dist2 += rij[d] * rij[d];
    if (dist2 == 0.0) return; // Skip self-interaction
    
    double r = sqrt(dist2);
    double pot_energy = compute_potential(r, pot_params);
    double force_magnitude = -pot_energy / dist2;
    
    for (int d = 0; d < 3; ++d) forcei[d] += massj * force_magnitude * rij[d];
}

extern "C" __global__ void kernel_entry(double* pos, double* mass, const double* pot_params, double* force, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return; // Bounds check
    
    double ri[3];
    for (int d = 0; d < 3; ++d) ri[d] = pos[idx * 3 + d];
    
    __shared__ double shared_force[3];
    for (int d = 0; d < 3; ++d) shared_force[d] = 0.0;
    
    for (long long j = 0; j < N; ++j) {
        if (idx == j) continue; // Skip self-interaction
        double rj[3];
        for (int d = 0; d < 3; ++d) rj[d] = pos[j * 3 + d];
        compute_force(ri, rj, mass[idx], mass[j], pot_params, shared_force);
    }
    
    // Remove the sync here to introduce the race
    // __syncthreads();
    
    for (int d = 0; d < 3; ++d) force[idx * 3 + d] = shared_force[d];
}
