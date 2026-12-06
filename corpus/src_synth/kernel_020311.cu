// task: Compute the elastic stiffness tensor from atomic displacements (double, small strain calculation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* u,   // Atomic displacements (3D vectors)
    const int numAtoms, // Number of atoms
    double* S)         // Output elastic stiffness tensor (6x6 symmetric matrix)
{
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6 * numAtoms) return;

    long long atomIdx = i / 6;
    int componentIdx = i % 3;
    double sum = 0.0;

    for (int j = 0; j < numAtoms; ++j)
    {
        // Removed the if condition to serialize writes
        double r = u[j * 3 + componentIdx] - u[atomIdx * 3 + componentIdx];
        double dist2 = r * r;

        // Small strain approximation
        sum += r * r;
    }

    S[i] = sum / numAtoms; // WAW race introduced here
}
