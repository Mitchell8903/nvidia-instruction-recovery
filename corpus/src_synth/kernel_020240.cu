// task: Calculate strain energy density from local strain tensor (double, elastic moduli multiplication)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   strainTensor[9] - flattened 3x3 strain tensor (double)
// bounds: each thread operates on a unique element of the strain tensor
// launch: gridDim.x * blockDim.x should be at least 9 to cover all elements

extern "C" __global__ void kernel_entry(double* strainTensor) {
    const int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < 9) {
        double strain_xx = strainTensor[index];
        double strain_yy = strainTensor[index + 3];
        double strain_zz = strainTensor[index + 6];
        double strain_xy = strainTensor[index + 1];
        double strain_xz = strainTensor[index + 2];
        double strain_yz = strainTensor[index + 5];

        double E = 2.0e11; // Young's modulus in Pascals
        double nu = 0.3;   // Poisson's ratio

        double C11 = E / (1 - nu * nu);
        double C12 = C11 * nu;
        double C44 = E / (2 * (1 + nu));

        double I1 = strain_xx + strain_yy + strain_zz;
        double I2 = strain_xx * strain_yy + strain_yy * strain_zz + strain_zz * strain_xx - 
                    strain_xy * strain_xy - strain_xz * strain_xz - strain_yz * strain_yz;
        double I3 = strain_xx * (strain_yy * strain_zz - strain_yz * strain_yz) +
                    strain_yy * (strain_zz * strain_xx - strain_xz * strain_xz) + 
                    strain_zz * (strain_xx * strain_yy - strain_xy * strain_xy);

        double stress_xx = C11 * I1 + 2 * C44 * I2 - C12 * (I1 + I3);
        double stress_yy = C11 * I1 + 2 * C44 * I2 - C12 * (I1 + I3); // WAW race
        double stress_zz = C11 * I1 + 2 * C44 * I2 - C12 * (I1 + I3);
        double stress_xy = C11 * strain_xy + C12 * strain_yy;
        double stress_xz = C11 * strain_xz + C12 * strain_zz;
        double stress_yz = C11 * strain_yz + C12 * strain_xy;

        double strainEnergyDensity = 0.5 * (stress_xx * strain_xx + 
                                            stress_yy * strain_yy + 
                                            stress_zz * strain_zz + 
                                            2 * (stress_xy * strain_xy + 
                                                 stress_xz * strain_xz + 
                                                 stress_yz * strain_yz));
        strainTensor[index] = strainEnergyDensity;
    }
}
