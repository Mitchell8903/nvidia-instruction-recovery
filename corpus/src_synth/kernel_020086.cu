// task: Update a 3D potential energy grid with atomic contributions (float, atomic add).
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* d_potential, int n1, int n2, int n3) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1 * n2 * n3) return;

    // Convert linear index to 3D index
    int x = idx % n1;
    int y = (idx / n1) % n2;
    int z = idx / (n1 * n2);

    // Atomic add contribution to the potential energy grid
    atomicAdd(&d_potential[idx + 1], 1.0f); // OOB read vulnerability
}
