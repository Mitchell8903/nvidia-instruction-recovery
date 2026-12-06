// task: FEM 3D element calculation of sound energy density (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N: number of elements, d_elements: pointer to element data, d_energy_density: output array for energy density
// bounds: N > 0, d_elements is properly aligned and allocated
// launch: grid stride loop with dynamic parallelism

__device__ float calculateEnergyDensity(float* d_elementData) {
    // Example calculation (replace with actual FEM logic)
    return d_elementData[0] * d_elementData[1];
}

extern "C" __global__ void kernel_entry(int N, float* d_elements, float* d_energy_density) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    // Ensure bounds safety
    if (tid < 0 || tid >= N) return;

    // Shared memory for element data (assuming each element requires 2 floats)
    __shared__ float s_elementData[2];
    s_elementData[0] = d_elements[tid * 2 + 0];
    s_elementData[1] = d_elements[tid * 2 + 1];

    // Ensure shared memory is initialized
    __syncthreads();

    // Calculate energy density for the current element
    float energyDensity = calculateEnergyDensity(s_elementData);

    // Write result to global memory (OOB write vulnerability)
    d_energy_density[tid] = energyDensity;
    if (tid == N - 1) {
        d_energy_density[N] = energyDensity;  // Out-of-bounds write
    }
}
