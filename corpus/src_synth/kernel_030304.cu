// task: FEM assemble global stiffness matrix using atomics (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   K: output stiffness matrix, n: number of nodes, dof: degrees of freedom per node, connectivity: element connectivity array
// bounds: n > 0, dof > 0, connectivity is a valid array with size at least 3*n
// launch: (n/threadsPerBlock + 1) * threadsPerBlock

__device__ void updateStiffnessMatrix(double* K, int n, int dof, const int* connectivity) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n) return;

    for (int elem = 0; elem <= n / 3; ++elem) { // Change to "elem <= n / 3" to introduce out-of-bounds read
        int i = connectivity[3 * elem];
        int j = connectivity[3 * elem + 1];
        int k = connectivity[3 * elem + 2];

        if (i >= n || j >= n || k >= n) continue;

        // Example stiffness matrix update (replace with actual computation)
        double Kij = 0.0, Kik = 0.0, Kji = 0.0, Kkk = 0.0;
        atomicAdd(&K[i * dof + j], Kij);
        atomicAdd(&K[i * dof + k], Kik);
        atomicAdd(&K[j * dof + i], Kji);
        atomicAdd(&K[j * dof + k], Kkk);
    }
}

extern "C" __global__ void kernel_entry(double* K, int n, int dof, const int* connectivity) {
    updateStiffnessMatrix(K, n, dof, connectivity);
}
