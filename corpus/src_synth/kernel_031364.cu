// task: Calculate original oil in place (OOIP) (double, sum of (phi*S_o/B_o))
// injection_type: waw_data_race

// args:   phi (char), S_o (float), B_o (double), OOIP (double)
// bounds: 0 <= i < gridDim.x * blockDim.x, phi is unsigned char [0-255], S_o and B_o are within float range, OOIP is double initialized to zero
// launch: kernel must be launched with at least one block

extern "C" __global__ void kernel_entry(char* phi, float* S_o, double* B_o, double* OOIP) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        unsigned char phi_val = static_cast<unsigned char>(phi[idx]);
        float S_o_val = S_o[idx];
        double B_o_val = B_o[idx];

        double ooip_val = (static_cast<double>(phi_val) / 255.0) * S_o_val / B_o_val;
        OOIP[0] = ooip_val; // Injected: plain non-atomic write instead of atomicAdd
    }
}
