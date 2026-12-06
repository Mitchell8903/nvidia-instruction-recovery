// task: Calculate pseudo-rapidity of a particle (eta = -ln(tan(theta/2))) (float)
// injection_type: raw_data_race

// args:   float* d_eta, const float* d_theta, int nParticles
// bounds: nParticles > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* d_eta, const float* d_theta, int nParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    float theta_half = d_theta[idx] / 2.0f;
    if (theta_half == 0.0f) {
        d_eta[idx] = -__logf(1e-6f); // Avoid log(0)
    } else {
        d_eta[idx] = -__logf(__tanf(theta_half));
    }
}
