// task: Solve distance constraint using impulse-based method (float3 pos_A,B, inv_mass_A,B, Jacobian, float lambda)
// injection_type: war_data_race

// args:   pos_A: position of body A as float3; pos_B: position of body B as float3; inv_mass_A: inverse mass of body A as float; inv_mass_B: inverse mass of body B as float; Jacobian: Jacobian matrix as float[6]; lambda: Lagrange multiplier as float
// bounds: All inputs are valid floats. No explicit bounds on positions or masses.
// launch: Each thread handles one component of the position update.

extern "C" __global__ void kernel_entry(float3* pos_A, float3* pos_B, float* inv_mass_A, float* inv_mass_B, float* Jacobian, float* lambda) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 6) return; // Only update the first six components

    float inv_mass;
    if (idx < 3) {
        inv_mass = inv_mass_A[0];
    } else {
        inv_mass = inv_mass_B[0];
    }

    float delta_pos = Jacobian[idx] * lambda[idx];

    atomicAdd(&pos_A[idx / 3].x + idx % 3, -delta_pos * inv_mass);
    // Removed __syncthreads()
    atomicAdd(&pos_B[idx / 3].x + idx % 3, delta_pos * inv_mass);
}
