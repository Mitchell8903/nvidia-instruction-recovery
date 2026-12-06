// task: Compute effective relative permeability for upscaling (double, pseudo-function generation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* permeabilities - input array of permeabilities
//         int numPerms          - number of permeabilities in the array
//         double* relPerm         - output array for relative permeability
// bounds: numPerms > 0, permeabilities and relPerm are valid pointers
// launch: 1D grid with at least numPerms threads

__device__ __forceinline__ double calculateRelPerm(double perm) {
    // Simple pseudo-function to compute effective relative permeability
    return perm * perm;
}

extern "C" __global__ void kernel_entry(const double* permeabilities, int numPerms, double* relPerm) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numPerms) {
        // Injected WAW data race
        relPerm[0] = calculateRelPerm(permeabilities[idx]);
    }
}
