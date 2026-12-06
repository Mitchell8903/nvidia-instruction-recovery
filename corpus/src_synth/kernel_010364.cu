// task: Trinomial tree factors calculation (u, m, d, pu, pm, pd) (float).
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(float *u, float *m, float *d, float *pu, float *pm, float *pd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x) {
        m[idx] = 1.0f + m[idx]; // Swap read and write
        u[idx] = 1.0f + u[idx];
        d[idx] = 1.0f + d[idx];
        pu[idx] = 1.0f - pu[idx];
        pm[idx] = 1.0f - pm[idx];
        pd[idx] = 1.0f - pd[idx];
    }
}
