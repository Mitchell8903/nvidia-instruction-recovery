// task: Compute one-electron nuclear attraction integrals for Gaussian basis functions, single precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   nAtoms: number of atoms in the system, atomTypes: type of each atom, atomCharges: charge of each atom,
//         basisFunctionsPerAtom: number of Gaussian basis functions per atom, center: coordinates of each atom,
//         exponents: exponents for each Gaussian basis function, coefficients: coefficients for each Gaussian basis function
// bounds: nAtoms > 0, basisFunctionsPerAtom > 0, all arrays have dimensions [nAtoms * basisFunctionsPerAtom]
// launch: any grid/block size
extern "C" __global__ void kernel_entry(int nAtoms, int* atomTypes, float* atomCharges,
                                        int* basisFunctionsPerAtom, float3* center,
                                        float* exponents, float* coefficients, float* output) {
    long long atom1 = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom1 >= nAtoms) return;

    for (int i = 0; i < basisFunctionsPerAtom[atom1]; ++i) {
        float3 r1 = center[atom1];
        float exponent1 = exponents[atom1 * basisFunctionsPerAtom[atom1] + i];
        float coefficient1 = coefficients[atom1 * basisFunctionsPerAtom[atom1] + i];

        for (int atom2 = 0; atom2 < nAtoms; ++atom2) {
            long long atom2Thread = blockIdx.y * blockDim.y + threadIdx.y;
            if (atom2Thread >= basisFunctionsPerAtom[atom2]) continue;

            float3 r2 = center[atom2];
            float exponent2 = exponents[atom2 * basisFunctionsPerAtom[atom2] + atom2Thread];
            float coefficient2 = coefficients[atom2 * basisFunctionsPerAtom[atom2] + atom2Thread];

            for (int j = 0; j < basisFunctionsPerAtom[atom1]; ++j) {
                float3 r12 = make_float3(r2.x - r1.x, r2.y - r1.y, r2.z - r1.z);
                float exponentSum = exponent1 + exponent2;
                float prefactor = (exponent1 * coefficient1 * exponent2 * coefficient2) / sqrt(M_PI * exponentSum);

                for (int k = 0; k < basisFunctionsPerAtom[atom1]; ++k) {
                    output[atom1 * basisFunctionsPerAtom[atom1] + i * basisFunctionsPerAtom[atom2] + atom2Thread] += prefactor;
                }
            }
        }
    }
}
