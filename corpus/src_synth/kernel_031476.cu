// task: Calculate component molar densities (double, from phase densities and compositions)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_phase_densities: double pointer to phase densities array
//         h_compositions:  float pointer to composition array
//         d_molar_densities: double pointer to output molar densities array
//         n_phases:          int number of phases
//         n_components:      int number of components
// bounds: n_phases and n_components are positive integers
// launch: kernel grid size must be (n_phases, n_components), block size can vary but should be small for efficiency

extern "C" __global__ void kernel_entry(double* d_phase_densities, float* h_compositions, double* d_molar_densities, int n_phases, int n_components) {
    const long long phase_idx = blockIdx.x;
    const long long comp_idx = threadIdx.x;

    if (phase_idx < n_phases && comp_idx < n_components) {
        double molar_density = 0.0;
        for (int i = 0; i < n_phases; ++i) {
            double phase_density = d_phase_densities[i * n_components + comp_idx];
            float composition = h_compositions[comp_idx * n_phases + i];
            if (i % 2 == 0) { __syncthreads(); } // Divergent barrier
            molar_density += phase_density * composition;
        }
        d_molar_densities[phase_idx * n_components + comp_idx] = molar_density;
    }
}
