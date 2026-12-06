// task: Compute fugacity coefficients for EOS (double, per component, per phase)
// injection_type: safe

#include <cuda_runtime.h>

// args:   fugacity_coeffs: output array for fugacity coefficients
//         eos_params: array of parameters for each component and phase
//         num_components: number of components
//         num_phases: number of phases
// bounds: fugacity_coeffs has enough space for num_components * num_phases elements
// launch: grid size (num_phases, 1), block size (num_components, 1)
extern "C" __global__ void kernel_entry(double* fugacity_coeffs, double* eos_params, int num_components, int num_phases) {
    int component_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int phase_idx = blockIdx.y;

    if (component_idx >= num_components || phase_idx >= num_phases) {
        return;
    }

    // Example EOS formula: fugacity_coeff = eos_params[component_idx * num_phases + phase_idx]
    double fugacity_coeff = eos_params[component_idx * num_phases + phase_idx];

    // Bounds check
    if (component_idx < num_components && phase_idx < num_phases) {
        fugacity_coeffs[phase_idx * num_components + component_idx] = fugacity_coeff;
    }
}
