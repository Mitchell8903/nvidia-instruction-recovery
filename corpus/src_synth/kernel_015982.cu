// task: In-place update of sea ice thickness using melting and freezing (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_ice_thick: input ice thickness data, float pointer
//         out_ice_thick: output ice thickness data, float pointer
//         melt_rate: rate of melting per unit time, float
//         freeze_rate: rate of freezing per unit time, float
// bounds: grid size must match the dimensions of in_ice_thick and out_ice_thick
// launch: 1D block with at least as many threads as there are elements in ice thickness

extern "C" __global__ void kernel_entry(float* in_ice_thick, float* out_ice_thick, float melt_rate, float freeze_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float ice_thick = in_ice_thick[idx];
    ice_thick -= melt_rate * 0.1f; // example melting process
    ice_thick += freeze_rate * 0.1f; // example freezing process

    out_ice_thick[idx] = max(0.0f, min(2.0f, ice_thick)); // bounds check for valid thickness

    // Inject OOB read vulnerability
    float oob_value = in_ice_thick[idx + 1]; // Shifted index by +1
}
